from pathlib import Path
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request

ROOT = Path(os.environ.get("ZV_HOME", Path(__file__).resolve().parents[1]))
MODEL_DIR = ROOT / "models"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch():
    for name, spec in json.loads((MODEL_DIR / "sources.json").read_text("utf8")).items():
        path = MODEL_DIR / name
        if path.is_file() and digest(path) == spec["sha256"]:
            continue
        with tempfile.NamedTemporaryFile(dir=MODEL_DIR, delete=False) as f:
            tmp = Path(f.name)
        try:
            with urllib.request.urlopen(spec["url"], timeout=180) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(tmp) != spec["sha256"]:
                raise ValueError(f"Model checksum mismatch: {name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
