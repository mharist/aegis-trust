"""
scripts/download_assets.py — Download model & FAISS assets from GitHub Release.

Checks if the 3 required files exist in `assets/`. If any are missing,
downloads `aegis-trust-v2.0.0-assets.zip` from the v2.0.0 GitHub Release
and extracts them into `assets/`.
"""

from pathlib import Path
import urllib.request
import zipfile

RELEASE_ZIP_URL = (
    "https://github.com/mharist/aegis-trust/releases/download/"
    "v2.0.0/aegis-trust-v2.0.0-assets.zip"
)
ASSETS_DIR = Path("assets")
REQUIRED_FILES = [
    "multimodal_xgboost_fuser.json",
    "snopes_faiss.index",
    "snopes_metadata.pkl",
]


def ensure_assets() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if all((ASSETS_DIR / name).exists() for name in REQUIRED_FILES):
        print("All model assets already present.")
        return

    zip_path = ASSETS_DIR / "assets.zip"
    print(f"Downloading model assets from {RELEASE_ZIP_URL}...")
    urllib.request.urlretrieve(RELEASE_ZIP_URL, zip_path)

    print("Extracting assets...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(ASSETS_DIR)
    zip_path.unlink(missing_ok=True)
    print("Assets ready.")


if __name__ == "__main__":
    ensure_assets()
