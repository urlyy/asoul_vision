"""Verify, back up and explicitly install a complete set of desktop models."""

import json
import shutil
import tempfile
from pathlib import Path

from asoul_vision.assets import RESOURCES, verify_models

FILES = (*RESOURCES, "manifest.json")


def copy_set(source, dest):
    for name in FILES:
        shutil.copyfile(source / name, dest / name)
    return verify_models(dest)


def run(args):
    candidate = args.candidate.resolve()
    active = args.models.resolve()
    if candidate == active:
        raise ValueError("Choose separate candidate and active directories")
    old = verify_models(active)
    new = verify_models(candidate)
    changes = [name for name in RESOURCES if old[name] != new[name]]
    print(json.dumps(dict(changed=changes, apply=args.apply), indent=2))
    if not args.apply or not changes:
        return
    if not args.backup:
        raise ValueError("An explicit new --backup directory is required with --apply")
    backup = args.backup.resolve()
    if any(backup == p or p in backup.parents for p in (active, candidate)):
        raise ValueError("Keep the backup outside the active and candidate model directories")
    backup.mkdir(parents=True, exist_ok=False)
    if copy_set(active, backup) != old:
        raise ValueError("Active files changed during backup")
    with tempfile.TemporaryDirectory(dir=active) as temp:
        staging = Path(temp)
        if copy_set(candidate, staging) != new:
            raise ValueError("Candidate changed while staging")
        if verify_models(active) != old:
            raise ValueError("Active models changed since backup")
        installed = []
        try:
            for name in (*changes, "manifest.json"):
                (staging / name).replace(active / name)
                installed.append(name)
            if verify_models(active) != new:
                raise ValueError("Installed files do not match the candidate")
        except BaseException:
            for name in reversed(installed):
                shutil.copyfile(backup / name, staging / name)
                (staging / name).replace(active / name)
            verify_models(active)
            raise
    print(f"Backed up {active} to {backup}")
