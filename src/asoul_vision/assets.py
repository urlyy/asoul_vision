"""Runtime resources. Only these six model files may enter a release."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import urlopen


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "catalog/outfits.json").is_file():
            return parent
    return Path.cwd()


PROJECT = project_root()
ROOT = Path(os.environ.get("ZV_HOME", PROJECT)).resolve()
def is_lite(root: Path) -> bool:
    path = root / "edition.json"
    return path.is_file() and json.loads(path.read_text("utf8"))["edition"] == "lite"


MODEL_DIR = ROOT.parent / "models" if is_lite(ROOT) else ROOT / "models"
CLASSIFIERS = ("member-outfit-dinov3.onnx", "member-outfit-review.onnx", "member-outfit-visibility.onnx")
DETECTORS = ("person-yolo26n.onnx", "person-yolo26s.onnx")
REVIEW_POLICY = "review-policy.json"
RESOURCES = (*DETECTORS, *CLASSIFIERS, REVIEW_POLICY)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            stream.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value) -> None:
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def read_manifest(model_dir: Path = MODEL_DIR) -> dict:
    # Lite trusts the manifest embedded in the signed installer, never a file
    # copied alongside externally supplied ONNX files.
    if model_dir == MODEL_DIR and is_lite(ROOT):
        model_dir = ROOT / "models"
    manifest = json.loads((model_dir / "manifest.json").read_text("utf8"))
    if set(manifest) != set(RESOURCES):
        raise ValueError("Expected exactly the six runtime model files in models/manifest.json")
    for name, spec in manifest.items():
        if not re.fullmatch("[0-9a-f]{64}", spec["sha256"]) or not isinstance(spec["size"], int) or spec["size"] <= 0:
            raise ValueError(f"Invalid manifest entry for {name}")
    return manifest


def inspect_models(model_dir: Path = MODEL_DIR) -> dict:
    spec = {}
    for name in RESOURCES:
        path = model_dir / name
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or invalid {path}. Run asoul models download.")
        spec[name] = {"sha256": digest(path), "size": path.stat().st_size}
    policy = json.loads((model_dir / "review-policy.json").read_text("utf8"))
    if policy["models"] != {name: spec[name]["sha256"] for name in CLASSIFIERS}:
        raise ValueError("Review policy does not match the active classifiers.")
    return spec


def verify_models(model_dir: Path = MODEL_DIR) -> dict:
    expected = read_manifest(model_dir)
    for name, info in inspect_models(model_dir).items():
        if expected[name] != info:
            raise ValueError(f"{name} does not match models/manifest.json")
    return expected


def write_manifest(model_dir: Path = MODEL_DIR) -> dict:
    spec = inspect_models(model_dir)
    write_json(model_dir / "manifest.json", spec)
    return spec


def download_models(base_url: str, model_dir: Path = MODEL_DIR) -> None:
    """Keep the installed set intact if a transfer fails."""
    manifest = read_manifest(model_dir)
    with tempfile.TemporaryDirectory(dir=model_dir) as tmp:
        for name, spec in manifest.items():
            current = model_dir / name
            if current.is_file() and current.stat().st_size == spec["size"] and digest(current) == spec["sha256"]:
                continue
            target = Path(tmp) / name
            with urlopen(f"{base_url.rstrip('/')}/{name}", timeout=180) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if target.stat().st_size != spec["size"] or digest(target) != spec["sha256"]:
                raise ValueError(f"Bad download for {name}")
        for target in Path(tmp).iterdir():
            target.replace(model_dir / target.name)
    verify_models(model_dir)
