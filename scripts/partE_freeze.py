"""Prints pinned requirement lines for the packages the code imports (run in the environment that built the models).
Run: python scripts/partE_freeze.py"""
from importlib import metadata

PKGS = ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost", "shap", "joblib", "torch",
        "transformers", "sentence-transformers", "chromadb", "fastapi", "uvicorn", "httpx", "pydantic"]
for p in PKGS:
    try:
        print(f"{p}=={metadata.version(p).split('+')[0]}")
    except metadata.PackageNotFoundError:
        print(f"# {p}: NOT INSTALLED")
