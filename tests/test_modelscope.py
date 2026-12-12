"""ModelScope release tests use generated weights and never contact a repository."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from asoul_vision.assets import CLASSIFIERS, RESOURCES, REVIEW_POLICY, digest, write_json, write_manifest
from tools import modelscope_models as ms


class ModelScopeTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.models = root / "models"
        self.models.mkdir()
        self.target = root / "Lite app" / "models"
        self.tag = "v1.2.3"
        self.repo = "owner-name/model_v1.2"
        self.enterContext(patch.object(ms, "MODELS", self.models))
        self.enterContext(patch.object(ms, "version_tag", return_value=self.tag))
        self.run_cli = self.enterContext(patch.object(ms.subprocess, "run"))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        for name in RESOURCES:
            (self.models / name).write_bytes(name.encode())
        hashes = {name: digest(self.models / name) for name in CLASSIFIERS}
        write_json(self.models / REVIEW_POLICY, {"models": hashes})
        self.expected = write_manifest(self.models)
        (self.models / "dataset.zip").write_bytes(b"private")

    def test_preview_is_offline_and_shows_versioned_files(self):
        ms.main(["--repo", self.repo])
        text = self.output.getvalue()
        self.assertIn(f"https://www.modelscope.cn/models/{self.repo}/tree/master/{self.tag}", text)
        self.assertIn(f"{self.tag}/manifest.json", text)
        self.assertIn(" ".join(ms.download_command(self.repo, self.tag, "download")), text)
        self.assertNotIn("dataset.zip", text)
        self.run_cli.assert_not_called()

    def test_default_preview_uses_release_repo_and_ms_hub(self):
        ms.main([])
        text = self.output.getvalue()
        self.assertIn(ms.repo_url(), text)
        self.assertIn("uvx --default-index https://pypi.org/simple --from modelscope-hub==", text)
        self.assertIn(f"ms-hub download {ms.MODEL_REPO} {self.tag}/", text)
        self.assertNotIn("--token", text)
        self.run_cli.assert_not_called()

    def test_upload_only_clean_verified_directory(self):
        def upload(cmd, *, check):
            self.assertTrue(check)
            self.assertEqual(cmd[:-4], [*ms.MS_HUB, "upload", self.repo])
            folder = Path(cmd[-4])
            self.assertEqual(cmd[-3:], [self.tag, "--revision", "master"])
            self.assertNotEqual(folder, self.models)
            self.assertEqual({p.name for p in folder.iterdir()}, {*RESOURCES, "manifest.json"})
            for path in folder.iterdir():
                self.assertEqual(path.read_bytes(), (self.models / path.name).read_bytes())

        self.run_cli.side_effect = upload
        ms.main(["--repo", self.repo, "--upload"])
        self.run_cli.assert_called_once()
        self.assertFalse(Path(self.run_cli.call_args.args[0][-4]).exists())

    def test_reject_unverified_upload_and_ambiguous_flags(self):
        for options in (["--up"], ["--upload", "--download"], ["--upload", "--model-dir", "other"]):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                ms.main(["--repo", self.repo, *options])
        (self.models / RESOURCES[0]).write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            ms.preview(self.repo, upload=True)
        write_json(self.models / "manifest.json", {**self.expected, "dataset.zip": {}})
        with self.assertRaises(ValueError):
            ms.preview(self.repo, upload=True)
        self.run_cli.assert_not_called()

    def test_reject_untrusted_repository_names(self):
        for repo in ("", "../other", "a/b/c", "--token/value", "https://host/path", "a/b?x=1", "a/b c"):
            with self.subTest(repo=repo), self.assertRaises(ValueError):
                ms.download(repo, self.target)
        self.run_cli.assert_not_called()
        self.assertFalse(self.target.exists())

    def mock_download(self, cmd, *, check):
        self.assertTrue(check)
        files = [f"{self.tag}/{name}" for name in RESOURCES]
        self.assertEqual(
            cmd[:-1], [*ms.MS_HUB, "download", self.repo, *files, "--revision", "master", "--local-dir"]
        )
        cache = Path(cmd[-1])
        (cache / ".msc").touch()
        folder = cache / self.tag
        folder.mkdir()
        for name in RESOURCES:
            shutil.copyfile(self.models / name, folder / name)
        return folder

    def test_download_installs_only_six_files_with_no_version_subdirectory(self):
        self.run_cli.side_effect = self.mock_download
        ms.main(["--repo", self.repo, "--download", "--model-dir", str(self.target)])
        self.run_cli.assert_called_once()
        self.assertEqual({p.name for p in self.target.iterdir()}, set(RESOURCES))
        self.assertEqual(ms.inspect_models(self.target), self.expected)

    def test_remote_manifest_cannot_authorize_replacing_existing_models(self):
        def corrupt(*args, **kwargs):
            folder = self.mock_download(*args, **kwargs)
            (folder / RESOURCES[1]).write_bytes(b"untrusted")
            write_manifest(folder)

        self.run_cli.side_effect = corrupt
        self.target.mkdir(parents=True)
        old = self.target / RESOURCES[0]
        old.write_bytes(b"original")
        with self.assertRaises(ValueError):
            ms.download(self.repo, self.target)
        self.assertEqual(list(self.target.iterdir()), [old])
        self.assertEqual(old.read_bytes(), b"original")
