"""Preview, upload or fetch the six versioned desktop resources on ModelScope."""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from asoul_vision.assets import RESOURCES, inspect_models, read_manifest, verify_models  # noqa: E402
from tools.release_inputs import MODEL_REPO, version_tag  # noqa: E402

MODELS = ROOT / "models"
MANIFEST = "manifest.json"
MS_HUB = ("uvx", "--default-index", "https://pypi.org/simple", "--from", "modelscope-hub==0.7.3", "ms-hub")


def _validate_repo(repo: str) -> None:
    part = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
    if not re.fullmatch(f"{part}/{part}", repo) or ".." in repo:
        raise ValueError("Expected a ModelScope repository ID such as owner/name")


def repo_url(repo: str = MODEL_REPO) -> str:
    _validate_repo(repo)
    return f"https://www.modelscope.cn/models/{repo}/tree/master/{version_tag()}"


def download_command(repo: str, tag: str, folder: str) -> list[str]:
    _validate_repo(repo)
    files = [f"{tag}/{name}" for name in RESOURCES]
    return [*MS_HUB, "download", repo, *files, "--revision", "master", "--local-dir", folder]


def download(repo: str = MODEL_REPO, model_dir: Path = MODELS) -> dict:
    """Trust the checkout's manifest. CLI cache files stay in the temporary directory."""
    _validate_repo(repo)
    tag = version_tag()
    expected = read_manifest(MODELS)
    model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=model_dir) as tmp:
        subprocess.run(download_command(repo, tag, tmp), check=True)
        source = Path(tmp) / tag
        if source.is_symlink() or source.is_junction() or inspect_models(source) != expected:
            raise ValueError(f"Downloaded {tag} models do not match models/manifest.json")
        for name in RESOURCES:
            (source / name).replace(model_dir / name)
    return expected


def preview(repo: str = MODEL_REPO, *, upload: bool = False) -> None:
    """An upload always uses a new directory containing only verified release inputs."""
    url = repo_url(repo)
    tag = version_tag()
    if (MODELS / MANIFEST).is_symlink():
        raise ValueError("Expected a regular models/manifest.json")
    expected = verify_models(MODELS)
    print(url)
    print(f"{tag}/{MANIFEST}")
    for name in RESOURCES:
        print(f"{tag}/{name}  {expected[name]['size']} bytes  {expected[name]['sha256']}")
    print(" ".join(download_command(repo, tag, "download")))
    print(f"Copy the six files from download/{tag}/ to models/ next to the Lite executable.")
    if not upload:
        print("Preview only. No files uploaded.")
        return
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / tag
        folder.mkdir()
        for name in (*RESOURCES, MANIFEST):
            shutil.copyfile(MODELS / name, folder / name)
        if {p.name for p in folder.iterdir()} != {*RESOURCES, MANIFEST} or verify_models(folder) != expected:
            raise ValueError("Model files changed during staging")
        subprocess.run([*MS_HUB, "upload", repo, str(folder), tag, "--revision", "master"], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--repo", default=MODEL_REPO, help=f"ModelScope owner/name (default: {MODEL_REPO})")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--upload", action="store_true", help="Upload the verified files using the local CLI"
    )
    actions.add_argument("--download", action="store_true", help="Fetch and verify the six resources")
    parser.add_argument("--model-dir", type=Path, help="Destination for --download (default: models/)")
    args = parser.parse_args(argv)
    if args.model_dir is not None and not args.download:
        parser.error("--model-dir requires --download")
    try:
        if args.download:
            target = args.model_dir or MODELS
            models = download(args.repo, target)
            print(f"Verified {len(models)} files in {target}")
        else:
            preview(args.repo, upload=args.upload)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
