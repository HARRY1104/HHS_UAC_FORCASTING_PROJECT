"""
Root Streamlit Entrypoint for Cloud Deployment (Streamlit Community Cloud, Render, HuggingFace Spaces).
Seamlessly configures sys.path and executes the HHS UAC 3D Spatial Forecasting & Decision Intelligence Suite.
"""
import sys
from pathlib import Path

# Add project subfolder and repository root to sys.path
ROOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = ROOT_DIR / "HHS_UAC_Forecasting_Project"

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Import and execute the primary HHS UAC application
import app as uac_app

if __name__ == "__main__":
    if getattr(uac_app, "HAS_STREAMLIT", False) and uac_app.st.runtime.exists():
        uac_app.render_streamlit_app()
    else:
        uac_app.run_cli_self_test()
