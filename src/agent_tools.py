"""Interactive ML Agent tool definitions, NL parser, recommendations, and What-If engine.

Uses explicit JSON tool-calling schemas so the workflow matches production LLM
function-calling contracts while running 100% locally with zero API keys required.
Strictly leak-free: all predictions reuse the saved scaler and K-Means model.
"""
from __future__ import annotations

import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.explainability import DISPLAY_LABELS, explain_prediction, get_display_label
from src.preprocessing import FEATURES, predict_segment, transform_features, validate_customer_input

# Standard JSON tool-calling schemas (compatible with OpenAI / Gemini function calling).
AGENT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "estimate_customer_spending",
            "description": (
                "Parse a plain-English wholesale customer description into estimated annual "
                "spending across the six product categories (m.u./year)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "Fresh": {"type": "number", "minimum": 0},
                    "Milk": {"type": "number", "minimum": 0},
                    "Grocery": {"type": "number", "minimum": 0},
                    "Frozen": {"type": "number", "minimum": 0},
                    "Detergents_Paper": {"type": "number", "minimum": 0},
                    "Delicassen": {"type": "number", "minimum": 0, "description": "Displayed as Delicatessen."},
                },
                "required": FEATURES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_customer_segment",
            "description": (
                "Run the saved log1p -> StandardScaler -> K-Means pipeline to assign a customer "
                "segment, centroid distances, boundary fit, and feature-level drivers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    feat: {"type": "number", "minimum": 0} for feat in FEATURES
                },
                "required": FEATURES,
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_what_if_flip",
            "description": (
                "Find the smallest spending adjustments (combined and single-category) needed "
                "to move the customer across the K-Means decision boundary into the other segment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "target_cluster": {"type": "integer"},
                },
                "additionalProperties": False,
            },
        },
    },
]

# Business archetype baseline priors (quantiles of training data, NOT hardcoded magic numbers).
ARCHETYPE_QUANTILES: dict[str, dict[str, Any]] = {
    "cafe": {
        "keywords": ["cafe", "coffee shop", "coffeehouse", "espresso", "tea room", "bakery", "pastry", "bistro"],
        "quantiles": {"Fresh": 0.65, "Milk": 0.78, "Grocery": 0.42, "Frozen": 0.35, "Detergents_Paper": 0.30, "Delicassen": 0.62},
        "label": "Cafe / Bakery",
    },
    "restaurant": {
        "keywords": ["restaurant", "diner", "kitchen", "eatery", "catering", "caterer", "hotel", "resort", "hospitality", "horeca"],
        "quantiles": {"Fresh": 0.75, "Milk": 0.45, "Grocery": 0.38, "Frozen": 0.72, "Detergents_Paper": 0.28, "Delicassen": 0.58},
        "label": "Restaurant / Hospitality",
    },
    "supermarket": {
        "keywords": ["supermarket", "hypermarket", "grocery store", "grocer", "minimart", "mini-mart", "convenience store", "corner shop", "retail", "market"],
        "quantiles": {"Fresh": 0.42, "Milk": 0.78, "Grocery": 0.84, "Frozen": 0.38, "Detergents_Paper": 0.82, "Delicassen": 0.60},
        "label": "Grocery / Retail Store",
    },
    "deli": {
        "keywords": ["deli", "delicatessen", "gourmet", "specialty food", "butcher", "charcuterie"],
        "quantiles": {"Fresh": 0.62, "Milk": 0.55, "Grocery": 0.48, "Frozen": 0.45, "Detergents_Paper": 0.25, "Delicassen": 0.85},
        "label": "Deli / Specialty Food",
    },
    "cleaning": {
        "keywords": ["cleaning", "janitorial", "laundry", "facility", "office supplies", "distributor"],
        "quantiles": {"Fresh": 0.20, "Milk": 0.25, "Grocery": 0.55, "Frozen": 0.20, "Detergents_Paper": 0.90, "Delicassen": 0.20},
        "label": "Supplies / Non-Food Focus",
    },
}

# Category synonyms mapped to exact internal model column names.
CATEGORY_SYNONYMS: dict[str, list[str]] = {
    "Fresh": ["fresh produce", "fresh food", "produce", "vegetables", "veggies", "fruits", "seafood", "meat", "fresh"],
    "Milk": ["milk and dairy", "dairy", "milk", "cheese", "yogurt", "butter", "cream"],
    "Grocery": ["groceries", "grocery", "dry goods", "staples", "pantry", "canned", "packaged"],
    "Frozen": ["frozen goods", "frozen food", "frozen", "ice cream", "freezer"],
    "Detergents_Paper": ["detergents and paper", "detergent and paper", "paper goods", "paper towels", "cleaning supplies", "detergents", "detergent", "paper", "cleaning", "soap", "hygiene"],
    "Delicassen": ["delicatessen", "delicassen", "deli items", "deli", "gourmet", "specialty", "charcuterie"],
}

SIZE_MULTIPLIERS: list[tuple[list[str], float, str]] = [
    (["tiny", "micro", "very small", "minimal scale"], 0.45, "Very small"),
    (["small", "compact", "boutique", "local", "corner", "independent"], 0.68, "Small"),
    (["mid-sized", "mid sized", "midsize", "medium", "moderate-sized", "average-sized"], 1.0, "Mid-sized"),
    (["high-volume", "high volume", "massive", "huge", "enterprise", "major", "chain", "warehouse"], 1.85, "High-volume"),
    (["large", "big", "busy", "established"], 1.45, "Large"),
]

# Phrase modifiers ordered longest-first so negations/qualifiers match cleanly.
INTENSITY_PATTERNS: list[tuple[list[str], str, float]] = [
    (["none", "zero", "no ", "without ", "doesn't buy", "does not buy", "never buys"], "zero", 0.0),
    (["very little", "hardly any", "almost no", "barely any", "extremely low", "very low", "negligible"], "very_low", 0.14),
    (["little", "low", "minimal", "light", "rarely", "modest", "not much", "small amount"], "low", 0.32),
    (["some", "moderate", "average", "normal", "decent", "steady", "regular"], "moderate", 1.0),
    (["tons of", "huge amount", "massive", "extremely high", "very high", "mostly", "mainly", "primarily", "heavily"], "very_high", 2.35),
    (["lots of", "a lot of", "heavy on", "heavy", "high", "plenty of", "bulk", "strong", "big on", "focus on"], "high", 1.80),
]

EXAMPLE_AGENT_PROMPTS: list[str] = [
    "A mid-sized cafe buying lots of milk and fresh produce, very little detergent",
    "A large retail supermarket stocking heavy groceries, paper goods, and milk, with minimal frozen",
    "A small restaurant ordering mostly fresh vegetables and frozen seafood, almost no cleaning supplies",
    "A high-volume gourmet deli buying plenty of fresh, delicatessen, and dairy, moderate grocery",
]


def _parse_money_token(token: str) -> float | None:
    """Convert numeric tokens like '15,000', '18k', or '2.5k' into float m.u."""
    cleaned = token.strip().lower().replace(",", "").replace("$", "").replace("€", "").replace("£", "")
    multiplier = 1.0
    if cleaned.endswith("k"):
        multiplier = 1000.0
        cleaned = cleaned[:-1]
    elif cleaned.endswith("m"):
        multiplier = 1_000_000.0
        cleaned = cleaned[:-1]
    try:
        val = float(cleaned) * multiplier
        return max(0.0, val) if np.isfinite(val) else None
    except ValueError:
        return None


def _split_clauses(text: str) -> list[str]:
    """Split natural-language description into short semantic clauses."""
    parts = re.split(r"[,;.\n]|\band\b|\bbut\b|\bwhile\b|\bwith\b", text.lower())
    return [p.strip() for p in parts if p.strip()]


def parse_customer_description(
    description: str,
    training_df: pd.DataFrame,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> dict[str, Any]:
    """Parse plain English into structured spending estimates (strictly JSON-serializable).

    Uses dataset quantiles as anchors so estimates stay grounded in the real UCI distribution.
    Returns both the `tool_call` payload and human-readable parsing notes.
    """
    text = (description or "").strip()
    if not text:
        raise ValueError("Please enter a customer description.")

    feature_list = list(features)
    low_text = text.lower()
    medians = {f: float(training_df[f].median()) for f in feature_list}
    quantiles_cache = {
        f: lambda q, col=f: float(training_df[col].quantile(q))
        for f in feature_list
    }

    # 1. Detect business archetype prior.
    detected_archetype = "General Wholesale Buyer"
    estimates = {f: medians[f] for f in feature_list}
    for _key, cfg in ARCHETYPE_QUANTILES.items():
        if any(kw in low_text for kw in cfg["keywords"]):
            detected_archetype = cfg["label"]
            estimates = {f: quantiles_cache[f](cfg["quantiles"][f]) for f in feature_list}
            break

    # 2. Detect overall business size multiplier.
    size_mult = 1.0
    detected_size = "Standard (baseline)"
    for keywords, mult, label in SIZE_MULTIPLIERS:
        if any(kw in low_text for kw in keywords):
            size_mult = mult
            detected_size = label
            break

    estimates = {f: estimates[f] * size_mult for f in feature_list}

    # 3. Scan clauses for explicit numbers and relative intensity qualifiers per category.
    matched_signals: list[str] = []
    explicit_overrides: set[str] = set()

    # Check direct "category: number" or "number [on/of/in] category" patterns first.
    for feat in feature_list:
        for syn in sorted(CATEGORY_SYNONYMS[feat], key=len, reverse=True):
            # e.g. "fresh: 18,000" or "fresh 18k"
            m_after = re.search(rf"\b{re.escape(syn)}\b\s*[:=-]?\s*[\$€£]?\s*(\d[\d,]*(?:\.\d+)?[km]?)\b", low_text)
            # e.g. "18k on fresh" or "$12,000 in milk"
            m_before = re.search(rf"[\$€£]?\s*(\d[\d,]*(?:\.\d+)?[km]?)\s+(?:m\.?u\.?\s+)?(?:on|of|in|for)?\s*{re.escape(syn)}\b", low_text)
            match = m_after or m_before
            if match:
                parsed_val = _parse_money_token(match.group(1))
                if parsed_val is not None:
                    estimates[feat] = parsed_val
                    explicit_overrides.add(feat)
                    matched_signals.append(f"{get_display_label(feat)}: explicit {parsed_val:,.0f} m.u./yr")
                    break

    # Now scan clause-by-clause for intensity words like "lots of milk" / "very little detergent".
    clauses = _split_clauses(text)
    current_intensity: tuple[str, float] | None = None
    for clause in clauses:
        # Update intensity if this clause states a modifier; carry forward for lists like "lots of milk and fresh".
        found_intensity: tuple[str, float] | None = None
        for phrases, tag, mult in INTENSITY_PATTERNS:
            if any(ph in clause for ph in phrases):
                found_intensity = (tag, mult)
                break
        if found_intensity is not None:
            current_intensity = found_intensity

        if current_intensity is None:
            continue

        tag, mult = current_intensity
        # Find categories mentioned in this clause.
        clause_cats: list[str] = []
        for feat in feature_list:
            if feat in explicit_overrides:
                continue
            if any(re.search(rf"\b{re.escape(syn)}\b", clause) for syn in CATEGORY_SYNONYMS[feat]):
                clause_cats.append(feat)

        for feat in clause_cats:
            if tag == "zero":
                new_val = 0.0
            elif tag == "very_low":
                new_val = quantiles_cache[feat](0.08) * size_mult
            elif tag == "low":
                new_val = quantiles_cache[feat](0.20) * size_mult
            elif tag == "moderate":
                new_val = quantiles_cache[feat](0.50) * size_mult
            elif tag == "high":
                new_val = quantiles_cache[feat](0.82) * size_mult
            else:  # very_high
                new_val = quantiles_cache[feat](0.92) * size_mult

            # Guard against accidental huge inflation above training max * 1.15.
            cap = float(training_df[feat].max()) * 1.15
            estimates[feat] = float(np.clip(new_val, 0.0, cap))
            matched_signals.append(f"{get_display_label(feat)}: '{tag.replace('_', ' ')}' → {estimates[feat]:,.0f} m.u./yr")

    # Round cleanly to nearest 50 m.u. (except exact 0 or explicit amounts).
    final_estimates: dict[str, float] = {}
    for feat in feature_list:
        val = max(0.0, float(estimates[feat]))
        if feat in explicit_overrides or val == 0.0:
            final_estimates[feat] = round(val, 0)
        else:
            final_estimates[feat] = float(round(val / 50.0) * 50.0)

    # Validate through the exact same schema guard as manual UI inputs.
    validate_customer_input(final_estimates, features=feature_list)

    tool_call = {
        "tool": "estimate_customer_spending",
        "arguments": final_estimates,
    }

    return {
        "description": text,
        "detected_archetype": detected_archetype,
        "detected_size": detected_size,
        "estimates": final_estimates,
        "matched_signals": matched_signals,
        "tool_call": tool_call,
    }


def _scaled_to_raw_spending(x_scaled: np.ndarray, scaler: Any) -> np.ndarray:
    """Invert StandardScaler -> log1p back to non-negative raw spending (m.u./year)."""
    x_log = scaler.inverse_transform(x_scaled.reshape(1, -1))[0]
    x_raw = np.expm1(np.maximum(x_log, 0.0))
    return np.maximum(x_raw, 0.0)


def compute_what_if_flip(
    values: Mapping[str, Any] | pd.Series,
    model: Any,
    scaler: Any,
    features: list[str] | tuple[str, ...] = FEATURES,
    training_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute the smallest spending changes required to flip a customer to the other segment.

    Computes two mathematically grounded counterfactuals:
    1. Shortest combined change across all 6 features (orthogonal projection onto the
       K-Means decision hyperplane in log1p + scaled space).
    2. Top single-feature flip options (changing just ONE category at a time).

    Every returned counterfactual is verified by passing it through `predict_segment()`.
    """
    feature_list = list(features)
    expl = explain_prediction(values, model=model, scaler=scaler, features=feature_list)
    x_scaled = expl["x_scaled"]
    centers = expl["centers"]
    cid = expl["cluster"]
    other_cid = expl["nearest_other_cluster"]

    if cid == other_cid:
        return {
            "available": False,
            "reason": "Only one cluster exists in the model.",
        }

    c_a = centers[cid]
    c_b = centers[other_cid]
    w = c_b - c_a
    w_norm_sq = float(np.dot(w, w))
    midpoint = 0.5 * (c_a + c_b)

    if w_norm_sq <= 1e-12:
        return {"available": False, "reason": "Cluster centroids coincide."}

    # Floor in scaled space corresponding to raw spending = 0 (log1p(0) = 0).
    zero_raw_df = pd.DataFrame([dict.fromkeys(feature_list, 0.0)], columns=feature_list)
    zero_scaled = scaler.transform(zero_raw_df)[0]

    # 1. Combined minimum-L2-distance perturbation toward the hyperplane.
    alpha_base = float(np.dot(midpoint - x_scaled, w) / w_norm_sq)
    combined_changes: list[dict[str, Any]] = []
    combined_values: dict[str, float] | None = None
    combined_verified = False

    for eps in (0.01, 0.03, 0.06, 0.12, 0.25, 0.5):
        x_cf = np.maximum(x_scaled + (alpha_base + eps) * w, zero_scaled)
        raw_cf = _scaled_to_raw_spending(x_cf, scaler)
        raw_cf_rounded = {f: float(round(raw_cf[i], 0)) for i, f in enumerate(feature_list)}
        if predict_segment(raw_cf_rounded, model=model, scaler=scaler, features=feature_list) == other_cid:
            combined_values = raw_cf_rounded
            combined_verified = True
            for i, feat in enumerate(feature_list):
                old_v = expl["raw_values"][feat]
                new_v = raw_cf_rounded[feat]
                delta = new_v - old_v
                pct = ((new_v - old_v) / old_v * 100.0) if old_v > 0 else None
                combined_changes.append(
                    {
                        "feature": feat,
                        "label": get_display_label(feat),
                        "current": round(old_v, 0),
                        "target": round(new_v, 0),
                        "delta": round(delta, 0),
                        "delta_pct": round(pct, 1) if pct is not None else None,
                        "scaled_shift": round(float(x_cf[i] - x_scaled[i]), 3),
                    }
                )
            break

    # Sort combined changes by largest absolute scaled shift.
    combined_changes.sort(key=lambda r: abs(r["scaled_shift"]), reverse=True)

    # 2. Single-feature flip options (change ONLY one category).
    margin_dot = float(np.dot(midpoint - x_scaled, w))
    single_options: list[dict[str, Any]] = []

    for i, feat in enumerate(feature_list):
        if abs(w[i]) < 1e-6:
            continue
        delta_s_needed = margin_dot / float(w[i])
        # Push slightly past boundary so rounding preserves the flip.
        direction = 1.0 if delta_s_needed >= 0 else -1.0
        max_raw_cap = (
            float(training_df[feat].max()) * 2.5 if training_df is not None else 250000.0
        )

        flipped = False
        for extra in (0.02, 0.08, 0.18, 0.35):
            cand_scaled = x_scaled.copy()
            cand_scaled[i] = max(zero_scaled[i], x_scaled[i] + delta_s_needed + direction * extra)
            raw_cand = _scaled_to_raw_spending(cand_scaled, scaler)
            if raw_cand[i] > max_raw_cap:
                continue
            cand_dict = dict(expl["raw_values"])
            cand_dict[feat] = float(round(raw_cand[i], 0))
            if predict_segment(cand_dict, model=model, scaler=scaler, features=feature_list) == other_cid:
                old_v = expl["raw_values"][feat]
                new_v = cand_dict[feat]
                delta = new_v - old_v
                scaled_shift = abs(float(cand_scaled[i] - x_scaled[i]))
                single_options.append(
                    {
                        "feature": feat,
                        "label": get_display_label(feat),
                        "current": round(old_v, 0),
                        "target": round(new_v, 0),
                        "delta": round(delta, 0),
                        "direction": "Increase" if delta >= 0 else "Decrease",
                        "abs_delta_mu": round(abs(delta), 0),
                        "scaled_shift": round(scaled_shift, 3),
                    }
                )
                flipped = True
                break
        if not flipped:
            continue

    # Rank single-feature flips by smallest standardized log-space shift (most realistic relative move).
    single_options.sort(key=lambda r: (r["scaled_shift"], r["abs_delta_mu"]))

    return {
        "available": True,
        "current_cluster": int(cid),
        "target_cluster": int(other_cid),
        "combined_verified": combined_verified,
        "combined_target_values": combined_values,
        "combined_changes": combined_changes,
        "single_feature_options": single_options[:3],
    }


def generate_tailored_recommendations(
    explanation: dict[str, Any],
    profiles: dict[str, Any],
    description: str = "",
) -> list[dict[str, str]]:
    """Generate 2–3 tailored B2B cross-sell or retention recommendations."""
    cid = explanation["cluster"]
    info = profiles.get(str(cid), {})
    raw_vals = explanation["raw_values"]
    seg_means = info.get("mean_spending", {})
    low_text = description.lower()

    # Identify strongest spending categories and lowest under-indexed categories for THIS customer.
    ratios = {
        f: (raw_vals[f] / float(seg_means[f])) if float(seg_means.get(f, 0)) > 0 else 1.0
        for f in raw_vals
    }
    top_cat = max(raw_vals.keys(), key=lambda f: raw_vals[f])
    low_cats = sorted(raw_vals.keys(), key=lambda f: (ratios[f], raw_vals[f]))
    primary_cross_sell = low_cats[0]
    secondary_cross_sell = low_cats[1] if len(low_cats) > 1 else low_cats[0]

    recs: list[dict[str, str]] = []

    # 1. Retention / Loyalty play on customer's top category.
    recs.append(
        {
            "type": "Retention",
            "title": f"Lock in {get_display_label(top_cat)} Volume",
            "detail": (
                f"{get_display_label(top_cat)} is the customer's largest spend "
                f"({raw_vals[top_cat]:,.0f} m.u./yr). Offer scheduled standing-order delivery "
                f"or a quarterly rebate tier to protect core wallet share."
            ),
        }
    )

    # 2. Cross-sell play targeting customer's lowest relative category.
    recs.append(
        {
            "type": "Cross-Sell",
            "title": f"Test a Low-Risk {get_display_label(primary_cross_sell)} Trial",
            "detail": (
                f"Spend on {get_display_label(primary_cross_sell)} is low "
                f"({raw_vals[primary_cross_sell]:,.0f} m.u./yr vs segment avg "
                f"{float(seg_means.get(primary_cross_sell, 0)):,.0f} m.u./yr). "
                f"Bundle a starter case into their next {get_display_label(top_cat)} delivery "
                f"with an introductory discount."
            ),
        }
    )

    # 3. Boundary defense OR secondary expansion depending on distance fit.
    if explanation["boundary_label"] == "Near segment boundary":
        recs.append(
            {
                "type": "Boundary Defense",
                "title": "Monitor Borderline Segment Fit",
                "detail": (
                    f"This account sits near the boundary between Cluster {cid} and Cluster "
                    f"{explanation['nearest_other_cluster']} (distance margin "
                    f"{explanation['distance_margin']:.3f}). Pair {get_display_label(top_cat)} "
                    f"with {get_display_label(secondary_cross_sell)} to test whether they respond "
                    f"better to Cluster {explanation['nearest_other_cluster']} bundles."
                ),
            }
        )
    elif any(kw in low_text for kw in ("cafe", "coffee", "restaurant", "hotel", "bakery")):
        recs.append(
            {
                "type": "Bundle Expansion",
                "title": "Hospitality Replenishment Combo",
                "detail": (
                    f"Pair high-frequency fresh/dairy drops with recurring "
                    f"{get_display_label(secondary_cross_sell)} stock-ups on one consolidated invoice "
                    f"to reduce delivery stops and lift average order value."
                ),
            }
        )
    else:
        recs.append(
            {
                "type": "Bundle Expansion",
                "title": f"Tiered {get_display_label(secondary_cross_sell)} Add-On",
                "detail": (
                    f"Introduce a volume-discount tier combining {get_display_label(top_cat)} "
                    f"and {get_display_label(secondary_cross_sell)} to lift basket breadth "
                    f"(suggested hypothesis to A/B test with the sales team)."
                ),
            }
        )

    return recs[:3]


def run_agent_workflow(
    description: str,
    model: Any,
    scaler: Any,
    profiles: dict[str, Any],
    training_df: pd.DataFrame,
    features: list[str] | tuple[str, ...] = FEATURES,
) -> dict[str, Any]:
    """Execute the full structured tool-calling ML Agent workflow."""
    feature_list = list(features)

    # Tool 1: NL -> structured JSON spending estimates.
    parsed = parse_customer_description(description, training_df=training_df, features=feature_list)
    estimates = parsed["estimates"]

    # Tool 2: Exact existing leak-free inference + explainability.
    explanation = explain_prediction(
        estimates,
        model=model,
        scaler=scaler,
        features=feature_list,
        profiles=profiles,
    )

    # Tool 3: Counterfactual What-If flip analysis.
    what_if = compute_what_if_flip(
        estimates,
        model=model,
        scaler=scaler,
        features=feature_list,
        training_df=training_df,
    )

    # Tailored B2B recommendations.
    recommendations = generate_tailored_recommendations(explanation, profiles, description=description)

    tool_trace = [
        parsed["tool_call"],
        {
            "tool": "predict_customer_segment",
            "arguments": estimates,
            "result": {
                "cluster": explanation["cluster"],
                "segment_name": profiles.get(str(explanation["cluster"]), {}).get("name", ""),
                "boundary_status": explanation["boundary_label"],
                "distances": {str(k): round(v, 4) for k, v in explanation["distances"].items()},
                "distance_affinity_pct": {str(k): v for k, v in explanation["affinity_pct"].items()},
                "top_drivers": [
                    {"feature": d["label"], "pull_score": d["pull_score"]}
                    for d in explanation["drivers_toward"][:3]
                ],
            },
        },
        {
            "tool": "compute_what_if_flip",
            "arguments": {"target_cluster": explanation["nearest_other_cluster"]},
            "result": {
                "combined_verified": what_if.get("combined_verified", False),
                "single_feature_options": [
                    {
                        "feature": opt["label"],
                        "direction": opt["direction"],
                        "current": opt["current"],
                        "target": opt["target"],
                        "delta": opt["delta"],
                    }
                    for opt in what_if.get("single_feature_options", [])
                ],
            },
        },
    ]

    return {
        "parsed": parsed,
        "explanation": explanation,
        "what_if": what_if,
        "recommendations": recommendations,
        "tool_trace": tool_trace,
    }
