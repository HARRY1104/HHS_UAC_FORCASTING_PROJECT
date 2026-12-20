# Deployment Guide — HHS UAC 3D Spatial Forecasting & Decision Intelligence Suite

This guide covers deploying the application using the hardened `streamlit_app.py` entrypoint.

## 1. Required Files & Directory Layout

```text
<repo-root>/
├── streamlit_app.py                          # Hardened deployment entrypoint (recommended)
├── requirements.txt                          # Python dependencies
├── DEPLOYMENT.md                             # This guide
└── HHS_UAC_Forecasting_Project/
    ├── app.py                                # Primary Streamlit application & CLI self-test
    ├── .streamlit/
    │   └── config.toml                       # Dark theme & server defaults
    ├── data/
    │   └── HHS_Unaccompanied_Alien_Children_Program.csv
    ├── models/                               # Serialized model artifacts (*.pkl)
    ├── notebooks/                            # Reproducible training notebooks
    └── src/                                  # Pipeline & evaluation modules
```

`streamlit_app.py` can also be placed directly inside `HHS_UAC_Forecasting_Project/`—it automatically detects whether `app.py` is nested under `HHS_UAC_Forecasting_Project/` or co-located in the same folder.

## 2. Dependencies

- **Python**: `3.10` or `3.11` recommended (matches `streamlit>=1.32.0` and `scikit-learn>=1.4.0`).
- **Packages** (`requirements.txt`):
  - `streamlit>=1.32.0`
  - `pandas>=2.1.0`
  - `numpy>=1.26.0`
  - `scipy>=1.11.0`
  - `scikit-learn>=1.4.0`
  - `statsmodels>=0.14.0`
  - `plotly>=5.19.0`

Install locally or in CI:

```bash
pip install -r requirements.txt
```

## 3. Environment Configuration

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HHS_UAC_PROJECT_DIR` | Auto-detected | Optional override path to the folder containing `app.py`. |
| `HHS_UAC_SHOW_TRACEBACK` | `0` | Set to `1` or `true` to show expandable diagnostic tracebacks inside the Streamlit UI on startup errors. |

## 4. Verification & Execution Paths

### A. CLI Self-Test (No Streamlit Server Required)
```bash
python3 streamlit_app.py
```
Expected output:
- Logs the resolved `project_dir` and `app_file`.
- Prints `=== DARK 3D SPATIAL STREAMLIT EDITION CLI SELF-TEST PASSED ===` with row counts and MAE metrics.
- Exits with code `0`.

### B. Streamlit Web UI
```bash
streamlit run streamlit_app.py
```
If `HHS_UAC_Forecasting_Project/app.py` or required dependencies are missing, the app renders a clear error banner in the UI instead of crashing silently.

## 5. Supported Hosting Platforms

### 1. Streamlit Community Cloud
- Push the repository to GitHub with `streamlit_app.py` and `requirements.txt` at the root.
- In [share.streamlit.io](https://www.google.com/search?q=https%3A%2F%2Fshare.streamlit.io), select your repository, branch `main`, and set **Main file path** to `streamlit_app.py` (or `HHS_UAC_Forecasting_Project/app.py`).
- *Note*: Free-tier apps sleep after 12 hours of inactivity. Use the Playwright GitHub Actions workflow on a 6-hour cron schedule (`cron: "0 */6 * * *"`) if you want automated wake-ups.

### 2. Docker / Cloud VPS (Always-On, Zero Sleep Mode)
Create a `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t hhs-uac-suite .
docker run -d -p 8501:8501 --restart unless-stopped hhs-uac-suite
```

### 3. Managed Container Platforms (Railway, Fly.io, Google Cloud Run)
- Deploy using the `Dockerfile` above.
- Bind to the platform-assigned port (`--server.port=${PORT:-8501}`).
- On Google Cloud Run, set `--min-instances=1` to keep the container warm with zero cold-start or sleep screen.
