"""Stage content-addressed dataset and wardrobe assets for a tagged release."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def gh(*args):
    return subprocess.check_output(["gh",*map(str,args)],text=True,encoding="utf8")


def assets(tag):
    return {a["name"]:a for a in json.loads(gh("release","view",tag,"--json","assets"))["assets"]}


def verify_file(path, spec):
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=spec["sha256"] or path.stat().st_size!=spec["size"]:
        raise ValueError(f"Incorrect release input: {path.name}")


def stage(tag):
    manifest=json.loads(Path("release-assets.json").read_text("utf8"))
    releases=json.loads(gh("release","list","--limit","100","--json","tagName,isDraft"))
    if tag not in {r["tagName"] for r in releases}:
        gh("release","create",tag,"--verify-tag","--draft","--title","asoul_vision "+tag,"--generate-notes")
    existing=assets(tag)
    predecessors={}
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for name,spec in manifest.items():
            info=existing.get(name)
            expected="sha256:"+spec["sha256"]
            if not info:
                for release in releases:
                    prev=release["tagName"]
                    if prev==tag or release["isDraft"]:continue
                    if prev not in predecessors: predecessors[prev]=assets(prev)
                    old=predecessors[prev].get(name,{})
                    if old.get("digest")==expected:
                        gh("release","download",prev,"--pattern",name,"--dir",folder)
                        verify_file(folder/name,spec)
                        gh("release","upload",tag,folder/name)
                        break
                else:
                    raise RuntimeError(f"Stage new {name} on the draft {tag} before building")
                info=assets(tag)[name]
            if info["size"]!=spec["size"] or (info.get("digest") and info["digest"]!=expected):
                raise ValueError(f"Wrong release asset: {name}")
            model_asset = name in {"wardrobe.npz", "outfits.onnx"}
            if not info.get("digest") or model_asset or name.startswith("dataset-"):
                if not (folder/name).exists():gh("release","download",tag,"--pattern",name,"--dir",folder)
                verify_file(folder/name,spec)
            if model_asset:
                import shutil
                shutil.copyfile(folder/name,Path("models")/name)
            elif name.startswith("dataset-"):
                with ZipFile(folder/name) as archive:
                    archive.extractall(".")


if __name__=="__main__":
    stage(sys.argv[1])
