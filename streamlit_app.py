"""
HHS UAC 3D Spatial Forecasting & Decision Intelligence Suite
Production Deployment Entrypoint (Streamlit + CLI Self-Test)
============================================================
Usage:
    Streamlit deployment:  streamlit run streamlit_app.py
    CLI self-test mode:    python3 streamlit_app.py

Environment Variables:
    HHS_UAC_PROJECT_DIR  Optional path override for the project directory
                         containing `app.py`.
    HHS_UAC_SHOW_TRACEBACK  Set to "1" / "true" to display full tracebacks
                            inside the Streamlit UI on startup failure.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
import traceback
from pathlib import Path
from types import ModuleType
from typing import Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hhs_uac.deploy")


def resolve_project_paths() -> Tuple[Path, Path]:
    """
    Resolve and return `(project_dir, app_file)` without importing the app.

    Resolution order:
    1. `HHS_UAC_PROJECT_DIR` environment variable (if set).
    2. `./HHS_UAC_Forecasting_Project` relative to this entrypoint.
    3. The directory containing this entrypoint itself (if `app.py` is co-located).
    """
    here = Path(__file__).resolve().parent
    env_override = os.environ.get("HHS_UAC_PROJECT_DIR", "").strip()

    if env_override:
        project_dir = Path(env_override).expanduser().resolve()
        return project_dir, project_dir / "app.py"

    nested_dir = here / "HHS_UAC_Forecasting_Project"
    if nested_dir.is_dir():
        return nested_dir, nested_dir / "app.py"

    return here, here / "app.py"


def validate_deployment_paths(project_dir: Path, app_file: Path) -> None:
    """
    Validate that the project directory and primary application module exist
    before attempting to import them. Raises clear, actionable errors otherwise.
    """
    if not project_dir.exists():
        raise FileNotFoundError(
            f"Project directory not found: '{project_dir}'. "
            "Ensure the 'HHS_UAC_Forecasting_Project' folder is deployed alongside "
            "'streamlit_app.py', or set the HHS_UAC_PROJECT_DIR environment variable."
        )
    if not project_dir.is_dir():
        raise NotADirectoryError(
            f"Expected a directory for project root, but found a file: '{project_dir}'."
        )
    if not app_file.exists():
        raise FileNotFoundError(
            f"Primary application module not found: '{app_file}'. "
            "Confirm 'app.py' exists inside the project directory before deploying."
        )
    if not app_file.is_file():
        raise FileNotFoundError(
            f"Expected 'app.py' to be a Python file, but found: '{app_file}'."
        )


def load_app_module(project_dir: Path, app_file: Path) -> ModuleType:
    """
    Lazily import `app.py` from the validated project directory to avoid
    module-level import side effects.
    """
    validate_deployment_paths(project_dir, app_file)

    project_dir_str = str(project_dir)
    if project_dir_str not in sys.path:
        sys.path.insert(0, project_dir_str)

    spec = importlib.util.spec_from_file_location("hhs_uac_app", str(app_file))
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not create a module loader specification for '{app_file}'."
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules["hhs_uac_app"] = module
    spec.loader.exec_module(module)
    return module


def is_streamlit_runtime_active() -> Tuple[bool, object | None]:
    """
    Check whether Streamlit is installed and actively running a server session.
    """
    try:
        import streamlit as st
    except ImportError:
        return False, None

    try:
        active = bool(st.runtime.exists())
    except Exception:
        active = False
    return active, st


def _show_traceback_in_ui() -> bool:
    return os.environ.get("HHS_UAC_SHOW_TRACEBACK", "0").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _handle_startup_error(exc: Exception, st_module: object | None, is_st: bool) -> int:
    """
    Log full diagnostics to stderr and surface a clear error message in the UI
    (when running under Streamlit) or terminal (when running in CLI mode).
    """
    tb_text = traceback.format_exc()
    logger.error("Application startup failed: %s", exc)
    print(f"[ERROR] Application startup failed: {exc}", file=sys.stderr)
    print(tb_text, file=sys.stderr)

    if is_st and st_module is not None:
        st_module.set_page_config(
            page_title="HHS UAC Deployment Error",
            page_icon="⚠️",
            layout="centered",
        )
        st_module.error(
            f"**Application failed to start:** `{type(exc).__name__}: {exc}`"
        )
        st_module.info(
            "Verify that `HHS_UAC_Forecasting_Project/app.py`, `data/HHS_Unaccompanied_Alien_Children_Program.csv`, "
            "and all packages in `requirements.txt` are present in the deployment environment."
        )
        if _show_traceback_in_ui():
            with st_module.expander("Diagnostic Traceback"):
                st_module.code(tb_text)
    return 1


def main() -> int:
    """
    Main deployment execution flow:
    1. Detect runtime environment (Streamlit server vs. CLI).
    2. Resolve and validate project paths.
    3. Lazily import `app.py` inside the execution flow.
    4. Delegate to `render_streamlit_app()` or `run_cli_self_test()`.
    """
    is_st, st_module = is_streamlit_runtime_active()

    try:
        project_dir, app_file = resolve_project_paths()
        logger.info("Resolved project_dir=%s | app_file=%s", project_dir, app_file)

        app_module = load_app_module(project_dir, app_file)

        # Ensure relative data/asset paths resolve cleanly from the project directory
        prev_cwd = Path.cwd()
        os.chdir(project_dir)
        try:
            if is_st:
                render_fn = getattr(app_module, "render_streamlit_app", None)
                if not callable(render_fn):
                    raise AttributeError(
                        f"Module '{app_file}' is missing required callable 'render_streamlit_app()'."
                    )
                logger.info("Launching Streamlit UI via render_streamlit_app()")
                render_fn()
            else:
                cli_fn = getattr(app_module, "run_cli_self_test", None)
                if not callable(cli_fn):
                    raise AttributeError(
                        f"Module '{app_file}' is missing required callable 'run_cli_self_test()'."
                    )
                logger.info("Streamlit runtime not detected — running CLI self-test fallback")
                cli_fn()
        finally:
            os.chdir(prev_cwd)
        return 0

    except Exception as exc:
        return _handle_startup_error(exc, st_module, is_st)


if __name__ == "__main__":
    exit_code = main()
    # Avoid raising SystemExit inside an active Streamlit server script runner
    if exit_code != 0:
        is_st_active, _ = is_streamlit_runtime_active()
        if not is_st_active:
            sys.exit(exit_code)