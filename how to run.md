# How to Run — Wholesale Customer Segmentation Engine

This guide covers how to set up, test, train, and launch the **Wholesale Customer Segmentation Engine** dashboard.

> **Project folder:** Run all commands below from inside:
> `Wholesale_Customer_Segmentation/`

---

## Prerequisites

- **Python 3.12 or newer** (tested with Python `3.14.7`)
- **`pip`** (included with Python)

---

## Quick Start (If `.venv` Is Already Installed)

Open a terminal inside `Wholesale_Customer_Segmentation/` and run:

### Windows (PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

### Windows (Command Prompt)
```cmd
.venv\Scripts\activate.bat
streamlit run app.py
```

### macOS / Linux
```bash
source .venv/bin/activate
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## Full Setup From Scratch

If you are setting up the project for the first time (or recreating a damaged `.venv`):

### 1. Navigate to the project folder
```powershell
cd Wholesale_Customer_Segmentation
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Important:** `requirements.txt` pins `scikit-learn==1.9.1` to match the saved model artifacts in `models/`.

---

## Common Commands

### 1. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
- **Local URL:** http://localhost:8501
- Stop the server with `Ctrl + C` in the terminal.
- To run without auto-opening a browser window:
  ```bash
  streamlit run app.py --server.headless true
  ```

### 2. Run the Automated Test Suite
```bash
python -m pytest tests -v
```
This checks data validation, preprocessing consistency, model artifact loading, prediction edge cases, and Streamlit page rendering.

### 3. Retrain the Model & Regenerate Reports *(Optional)*
Only needed if you modify the dataset, change training parameters, or upgrade `scikit-learn`:
```bash
python src/train.py
```
This regenerates:
- `models/` (`kmeans_model.pkl`, `scaler.pkl`, `cluster_profiles.json`, `feature_config.json`)
- `data/processed/segmented_customers.csv`
- `reports/` (figures, `k_search.csv`, `dbscan_search.csv`, `model_comparison.csv`, `cluster_summary.csv`)

### 4. Open the EDA Notebook *(Optional)*
```bash
jupyter notebook notebooks/01_eda.ipynb
```

---

## Running Without Activating `.venv` (Windows PowerShell)

You can call the virtual environment executables directly from the workspace root:

```powershell
# Run tests
.\Wholesale_Customer_Segmentation\.venv\Scripts\python.exe -m pytest Wholesale_Customer_Segmentation\tests -v

# Start dashboard
.\Wholesale_Customer_Segmentation\.venv\Scripts\streamlit.exe run Wholesale_Customer_Segmentation\app.py
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'PIL'` (or `'joblib'`, `'matplotlib'`, `'pytest'`)
This happens if `.venv` is incomplete or corrupted (for example, `pillow` is installed as a dependency of `matplotlib`). Reinstall dependencies into `.venv`:

```powershell
# Restore pip if missing inside .venv
.\.venv\Scripts\python.exe -m ensurepip --upgrade

# Reinstall all required packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If `.venv` is still broken, delete `.venv` and repeat [Full Setup From Scratch](#full-setup-from-scratch).

### PowerShell blocks `Activate.ps1`
Run this once for the current PowerShell session:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Model compatibility warning or artifact error
Saved `.pkl` files depend on the `scikit-learn` version recorded in `models/feature_config.json` (`1.9.1`). If you see a version mismatch warning or load error, either install `scikit-learn==1.9.1` or regenerate the artifacts with:
```bash
python src/train.py
```
