"""Check the desktop model set, then build or verify release assets."""
import argparse
import json
import os
import plistlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from asoul_vision.assets import CLASSIFIERS, digest, verify_models, write_json  # noqa: E402
from asoul_vision.catalog import load_outfits  # noqa: E402

MODELS = ROOT / "models"
MODEL_REPO = "urlyydesu/asoul_vision"
EDITIONS = ("full", "lite")


NSIS_LIMIT = 2**31
MIB = 2**20


def check_size(bundle, executable):
    # The solid LZMA builder first collects the uncompressed payload. Leave room for
    # headers, the uninstaller and the WebView bootstrapper, which are not counted.
    payload = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file())
    app = executable.stat().st_size if executable.is_file() else 0
    remaining = NSIS_LIMIT - payload - app
    print(f"NSIS payload {(payload+app)/MIB:.1f} MiB, nominal headroom {remaining/MIB:.1f} MiB"
          + ("" if app else " (app executable not built yet)"))
    if remaining <= 0:
        raise ValueError("Uncompressed input exceeds the NSIS data block limit")
    if remaining < 32*MIB:
        print("Warning: low NSIS headroom. Check final installer size.", file=sys.stderr)
    return remaining


def version_tag():
    def toml(name):
        return tomllib.loads((ROOT / name).read_text("utf8"))

    def locked(name, package):
        return next(row["version"] for row in toml(name)["package"] if row["name"] == package)

    version = toml("pyproject.toml")["project"]["version"]
    versions = {version, locked("uv.lock", "asoul-vision"), toml("desktop/Cargo.toml")["package"]["version"],
                locked("desktop/Cargo.lock", "asoul_vision"),
                json.loads((ROOT / "desktop/tauri.conf.json").read_text("utf8"))["version"]}
    if len(versions) != 1 or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError(f"Inconsistent release versions {sorted(versions)}")
    return "v" + version


def classifier_interface(path):
    """Read one graph at a time. Publishing existing builds does not require ONNX Runtime."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return net.get_modelmeta().custom_metadata_map, [output.shape[1:] for output in net.get_outputs()]


def check_classifiers(folder, outfits):
    """Reject partial catalogs and experimental heads before packaging a desktop model set."""
    from asoul_vision.open_set import OpenSet

    expected = {(row["member"], key) for key, row in outfits.items()}
    order = None
    for name in CLASSIFIERS:
        meta, shapes = classifier_interface(folder / name)
        pairs = json.loads(meta["pairs"])
        if len(pairs) != len(expected) or set(map(tuple, pairs)) != expected:
            raise ValueError(f"{name}: member and outfit IDs do not match the catalog")
        if order is None:
            order = pairs
            if "open_set" not in meta or "portrait_check" not in meta:
                raise ValueError(f"{name}: missing open-set or portrait checks")
            policy = OpenSet(meta, pairs)
            if shapes != [[len(pairs)], [policy.evidence_width], [1536]]:
                raise ValueError(f"{name}: unexpected output shapes {shapes}")
        elif pairs != order or not shapes or shapes[0] != [len(pairs)]:
            raise ValueError(f"{name}: class order or output width differs from the primary model")


def edition_info(edition, repo=MODEL_REPO):
    if edition not in EDITIONS:
        raise ValueError("Unknown installer edition")
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", repo, re.ASCII) or ".." in repo:
        raise ValueError("Expected a public ModelScope owner/name")
    return {"edition": edition, "version": version_tag()[1:], "repo": repo}


def installer_name(tag, edition):
    return f"asoul_vision_{tag[1:]}_{edition}_x64-setup.exe"


def updater(edition):
    return "latest-lite.json" if edition == "lite" else "latest.json"


def mac_archive(tag):
    return f"asoul_vision_{tag[1:]}_full_macos_arm64.zip"


def outputs(tag, *, mac=True):
    names = []
    for edition in EDITIONS:
        exe = installer_name(tag, edition)
        names.extend((exe, exe + ".sig", updater(edition)))
    if mac:
        names.append(mac_archive(tag))
    return (*names, "SHA256SUMS.txt")


def validate_assets(names, tag, *, complete=False, mac=True):
    allowed = set(outputs(tag, mac=mac))
    if extra := set(names) - allowed:
        raise ValueError(f"Unexpected assets on release {tag} {sorted(extra)}")
    if complete and (missing := allowed - set(names)):
        raise ValueError(f"Release is incomplete {sorted(missing)}")


def tauri_config(edition, signed):
    base = json.loads((ROOT / "desktop/tauri.conf.json").read_text("utf8"))
    endpoint = base["plugins"]["updater"]["endpoints"][0].rsplit("/", 1)[0]
    bundle = {"createUpdaterArtifacts": signed}
    # Speed up local, unsigned Full builds. Published packages keep solid LZMA.
    if edition == "full" and not signed:
        bundle["windows"] = {"nsis": {"compression": "zlib"}}
    return {"bundle": bundle,
            "plugins": {"updater": {"endpoints": [f"{endpoint}/{updater(edition)}"]}}}


def build(tag, edition, signed, folder):
    if signed and not os.environ.get("TAURI_SIGNING_PRIVATE_KEY"):
        raise ValueError("Signed builds require the updater signing key")
    desktop = ROOT / "desktop"
    subprocess.run([sys.executable, "tools/bundle.py", "--edition", edition], cwd=ROOT, check=True)
    bundle = desktop / "bundle"
    if (bundle / "dataset").exists() or (bundle / "asoul_vision/dataset").exists():
        raise ValueError("Unexpected training data in bundle")
    if edition == "lite":
        if {p.name for p in (bundle / "models").iterdir()} != {"manifest.json"} or list(bundle.rglob("*.onnx")):
            raise ValueError("Lite must not contain model weights")
    else:
        verify_models(bundle / "models")
        env = dict(os.environ, PYTHONPATH=str(bundle), ZV_HOME=str(bundle), ZV_CPU="1")
        subprocess.run([sys.executable, "-B", "-m", "asoul_vision", "predict", "probe.webp"],
                       cwd=bundle, env=env, check=True)
    with TemporaryDirectory() as tmp:
        config = Path(tmp) / "edition.json"
        write_json(config, tauri_config(edition, signed))
        subprocess.run([shutil.which("npx") or "npx", "--yes", "--package=@tauri-apps/cli@2.13.0",
                        "--", "tauri", "build", "--bundles", "nsis", "--config", str(config)],
                       cwd=desktop, check=True)
    app = desktop / "target/release"
    check_size(bundle, app / "asoul_vision.exe")
    installer = app / "bundle/nsis" / f"asoul_vision_{tag[1:]}_x64-setup.exe"
    if not 0 < installer.stat().st_size < NSIS_LIMIT:
        raise ValueError("Installer is empty or exceeds GitHub's asset limit")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / installer_name(tag, edition)
    target.with_suffix(".exe.sig").unlink(missing_ok=True)
    shutil.copy2(installer, target)
    if signed:
        shutil.copy2(installer.with_suffix(".exe.sig"), target.with_suffix(".exe.sig"))
    print(f"{target}: {target.stat().st_size:,} bytes")


def check_mac(archive, tag):
    if not 0 < archive.stat().st_size < NSIS_LIMIT:
        raise ValueError("Invalid macOS archive size")
    with zipfile.ZipFile(archive) as app:
        executable = app.getinfo("asoul_vision.app/Contents/MacOS/asoul_vision")
        if not executable.file_size or app.testzip() is not None:
            raise ValueError("Invalid macOS application archive")
        info = plistlib.loads(app.read("asoul_vision.app/Contents/Info.plist"))
        if info.get("CFBundleShortVersionString") != tag[1:]:
            raise ValueError("macOS application version differs from the release tag")


def package(tag, folder, repo):
    """Build only the two signed Windows update channels, independent of macOS."""
    signatures = {}
    for edition in EDITIONS:
        name = installer_name(tag, edition)
        if not 0 < (folder / name).stat().st_size < NSIS_LIMIT:
            raise ValueError(f"Invalid installer size for {name}")
        signature = (folder / (name + ".sig")).read_text("utf8").strip()
        if not signature:
            raise ValueError(f"Missing updater signature for {name}")
        signatures[edition] = signature
    for edition in EDITIONS:
        url = f"https://github.com/{repo}/releases/download/{tag}/{installer_name(tag, edition)}"
        write_json(folder / updater(edition), {"version": tag[1:], "platforms": {
            "windows-x86_64": {"signature": signatures[edition], "url": url}}})
    *files, sums = [folder / name for name in outputs(tag, mac=False)]
    sums.write_text("".join(f"{digest(file)}  {file.name}\n" for file in files), encoding="utf8", newline="\n")
    return [*files, sums]


def gh(*args):
    return subprocess.check_output(["gh", "release", *map(str, args)], text=True, encoding="utf8")


def check_tag(tag, commit):
    """Check the remote tag again before writing, including for a delayed Mac build."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected the build commit SHA")
    repo = os.environ["GITHUB_REPOSITORY"]
    sha = subprocess.check_output(
        ["gh", "api", f"repos/{repo}/commits/{tag}", "--jq", ".sha"], text=True
    ).strip()
    if sha != commit:
        raise ValueError(f"Tag {tag} no longer matches the build commit")


def release_info(tag, *, draft, release_id=None):
    data = json.loads(gh("view", tag, "--json", "id,tagName,assets,isDraft,isPrerelease"))
    if data["isDraft"] != draft or data["isPrerelease"] or data["tagName"] != tag:
        raise ValueError(f"Unexpected release state for {tag}")
    if release_id is not None and data["id"] != release_id:
        raise ValueError(f"Release {tag} was replaced")
    return data["id"], {a["name"]: a for a in data["assets"]}


def check_upload(file, asset):
    if asset["size"] != file.stat().st_size or asset.get("digest") != "sha256:" + digest(file):
        raise ValueError(f"Upload size or checksum mismatch: {file.name}")


def publish_windows(tag, folder, commit):
    files = package(tag, folder, os.environ["GITHUB_REPOSITORY"])
    check_tag(tag, commit)
    releases = json.loads(gh("list", "--limit", "100", "--json", "tagName"))
    if tag not in {r["tagName"] for r in releases}:
        gh("create", tag, "--verify-tag", "--draft", "--title", f"asoul_vision {tag}",
           "--notes", "Windows 提供 Full 和 Lite。macOS 版通过验证后单独追加。", "--generate-notes")
    release_id, remote = release_info(tag, draft=True)
    validate_assets(remote, tag, mac=False)
    gh("upload", tag, *files, "--clobber")
    _, remote = release_info(tag, draft=True, release_id=release_id)
    validate_assets(remote, tag, complete=True, mac=False)
    for file in files:
        check_upload(file, remote[file.name])
    check_tag(tag, commit)
    gh("edit", tag, "--draft=false", "--latest")


def attach_mac(tag, folder, commit):
    """Append a verified archive without republishing or touching either updater channel."""
    archive = folder / mac_archive(tag)
    check_mac(archive, tag)
    check_tag(tag, commit)
    release_id, remote = release_info(tag, draft=False)
    validate_assets(remote, tag)
    *windows, checksum = outputs(tag, mac=False)
    sums = folder / checksum

    def windows_identity(assets):
        # Download counters can change while the archive uploads.
        return [(assets.get(name, {}).get("id"), assets.get(name, {}).get("digest")) for name in windows]

    lines = []
    for name in windows:
        item = remote.get(name, {})
        sha = item.get("digest") or ""
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", sha) or not item.get("size"):
            raise ValueError(f"Missing Windows asset or digest: {name}")
        lines.append(f"{sha[7:]}  {name}\n")

    # A previous attempt may have uploaded the archive but failed to replace the checksum file.
    if archive.name not in remote:
        validate_assets(remote, tag, complete=True, mac=False)
        sums.write_text("".join(lines), encoding="utf8", newline="\n")
        check_upload(sums, remote[checksum])
        gh("upload", tag, archive)
    else:
        check_upload(archive, remote[archive.name])
    _, current = release_info(tag, draft=False, release_id=release_id)
    validate_assets(current, tag)
    check_upload(archive, current[archive.name])
    if windows_identity(current) != windows_identity(remote):
        raise ValueError("Windows assets changed during macOS upload")
    lines.append(f"{digest(archive)}  {archive.name}\n")
    sums.write_text("".join(lines), encoding="utf8", newline="\n")
    if current.get(checksum, {}).get("digest") != "sha256:" + digest(sums):
        check_tag(tag, commit)
        gh("upload", tag, sums, "--clobber")
    _, final = release_info(tag, draft=False, release_id=release_id)
    validate_assets(final, tag, complete=True)
    if windows_identity(final) != windows_identity(remote):
        raise ValueError("Windows assets changed during checksum upload")
    check_upload(sums, final[checksum])
    check_upload(archive, final[archive.name])


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("tag", nargs="?", default=version_tag())
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--local", action="store_true", help="Offline preflight only")
    cli.add_argument("--models", type=Path, help="Check a candidate directory with --local")
    group.add_argument("--build", choices=(*EDITIONS, "both"), help="Build Windows NSIS packages")
    group.add_argument("--publish-windows", action="store_true", help="Publish both signed Windows editions")
    group.add_argument("--attach-macos", action="store_true", help="Append macOS to an existing release")
    cli.add_argument("--commit", help="Exact tag commit used by the build")
    cli.add_argument("--signed", action="store_true", help="Sign update installers with the configured key")
    args = cli.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+", args.tag):
        cli.error("Expected a version tag such as v2.0.0")
    if not args.attach_macos and args.tag != version_tag():
        cli.error(f"Expected {version_tag()}")
    if args.models and not args.local:
        cli.error("--models is only valid with --local")
    outfits = load_outfits(ROOT / "catalog/outfits.json")
    folder = ROOT / "dist/release" / args.tag
    if args.local:
        models = args.models or MODELS
        manifest = verify_models(models)
        check_classifiers(models, outfits)
        size = sum(entry["size"] for entry in manifest.values())
        print(f"{len(outfits)} outfits, {len(manifest)} files, {size:,} bytes")
        print(args.tag, *outputs(args.tag), sep="\n")
    elif args.publish_windows or args.attach_macos:
        if not args.commit:
            cli.error("Publishing requires --commit")
        action = publish_windows if args.publish_windows else attach_mac
        action(args.tag, folder, args.commit)
    else:
        for edition in (("lite", "full") if args.build == "both" else (args.build,)):
            build(args.tag, edition, args.signed, folder)


if __name__ == "__main__":
    main()
