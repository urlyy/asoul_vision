"""The release is closed to every file except the signed app and its pinned inputs."""
import json
import plistlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
import zipfile
from unittest.mock import patch

from asoul_vision.assets import (
    RESOURCES, CLASSIFIERS, digest, download_models, read_manifest, write_json, write_manifest,
)
from tools import release_inputs as release


class ReleaseInputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.root / "source"
        self.source.mkdir()
        self.tag = release.version_tag()
        for name in RESOURCES:
            (self.source / name).write_bytes(name.encode())
        hashes = {name: digest(self.source / name) for name in CLASSIFIERS}
        write_json(self.source / "review-policy.json", {"models": hashes})
        self.manifest = write_manifest(self.source)

    def test_both_app_and_bundle_count_towards_nsis(self):
        folder = self.root / "bundle"
        folder.mkdir()
        app = self.root / "app.exe"
        app.write_bytes(b"x" * 9)
        (folder / "model.onnx").write_bytes(b"x" * 6)
        with patch.object(release, "NSIS_LIMIT", 15), patch("builtins.print"):
            with self.assertRaises(ValueError):
                release.check_size(folder, app)

    def test_release_checks_members_order_and_full_open_set_outputs(self):
        outfits = {"a": {"member": "bella"}, "b": {"member": "diana"}}
        pairs = [["bella", "a"], ["diana", "b"]]
        main = dict(pairs=json.dumps(pairs), open_set="{}", portrait_check="v1")
        shapes = [[2], [177], [1536]]
        review = ({"pairs": main["pairs"]}, [[2]])
        with patch("asoul_vision.open_set.OpenSet") as policy, patch.object(
            release, "classifier_interface"
        ) as read:
            policy.return_value.evidence_width = 177
            read.side_effect = [(main, shapes), review, review]
            release.check_classifiers(self.source, outfits)
            self.assertEqual([call.args[0].name for call in read.call_args_list], list(CLASSIFIERS))
            for bad, reason in (
                ([(dict(main, pairs=json.dumps([pairs[0], pairs[0]])), shapes)], "catalog"),
                ([(dict(pairs=main["pairs"], open_set="{}"), shapes)], "portrait"),
                ([(main, [[2], [152], [1536]])], "shapes"),
                ([(main, shapes), (dict(pairs=json.dumps(pairs[::-1])), [[2]])], "order"),
                ([(main, shapes), review, (review[0], [[1]])], "width"),
            ):
                with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                    read.side_effect = bad
                    release.check_classifiers(self.source, outfits)

    def test_pins_are_the_only_model_inputs(self):
        self.assertEqual(set(read_manifest(release.MODELS)), set(RESOURCES))
        for name in ("dataset.zip", "labels.sqlite3", "archive.7z", "sample.png", "../dataset/data", "sam.onnx"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                release.validate_assets([*RESOURCES, name], self.tag)
        with self.assertRaises(ValueError):
            release.validate_assets(RESOURCES, self.tag, complete=True)
        write_json(self.source / "manifest.json", dict(self.manifest, **{"dataset.tar": {}}))
        with self.assertRaises(ValueError):
            read_manifest(self.source)

    def test_reject_existing_draft_extras_and_published_versions(self):
        for is_draft, extra in [(True, [{"name": "raw-images.tar.gz"}]), (False, [])]:
            response = json.dumps(dict(id=1, tagName=self.tag, assets=extra, isDraft=is_draft, isPrerelease=False))
            with patch.object(release, "gh", return_value=response), self.assertRaises(ValueError):
                _, files = release.release_info(self.tag, draft=True)
                release.validate_assets(files, self.tag, mac=False)

    def test_fresh_checkout_uses_only_pinned_files(self):
        dest = self.root / "clean"
        dest.mkdir()
        shutil.copyfile(self.source / "manifest.json", dest / "manifest.json")
        (self.source / "dataset.zip").write_bytes(b"not for upload")
        download_models(self.source.as_uri(), dest)
        self.assertEqual({p.name for p in dest.iterdir()}, {*RESOURCES, "manifest.json"})
        (dest / RESOURCES[0]).write_bytes(b"existing")
        (self.source / RESOURCES[-1]).write_bytes(b"changed")
        (dest / RESOURCES[-1]).unlink()
        with self.assertRaises(ValueError):
            download_models(self.source.as_uri(), dest)
        self.assertEqual((dest / RESOURCES[0]).read_bytes(), b"existing")

    def test_two_independent_update_channels_and_no_extra_files(self):
        folder = self.root / "artifacts"
        folder.mkdir()
        (folder / "dataset.zip").write_bytes(b"private")
        for edition in release.EDITIONS:
            name = release.installer_name(self.tag, edition)
            (folder / name).write_bytes(edition.encode())
            (folder / (name + ".sig")).write_text("signature-" + edition)
            config = release.tauri_config(edition, True)
            url = config["plugins"]["updater"]["endpoints"][0]
            self.assertTrue(url.endswith("/" + release.updater(edition)))
            self.assertTrue(config["bundle"]["createUpdaterArtifacts"])
        files = release.package(self.tag, folder, "owner/project")
        names = {p.name for p in files}
        self.assertEqual(len(names), 7)
        self.assertNotIn(release.mac_archive(self.tag), names)
        self.assertNotIn("dataset.zip", names)
        self.assertFalse(names.intersection(RESOURCES))
        release.validate_assets(names, self.tag, complete=True, mac=False)
        for edition in release.EDITIONS:
            info = json.loads((folder / release.updater(edition)).read_text("utf8"))
            self.assertEqual(info["version"], self.tag[1:])
            app = info["platforms"]["windows-x86_64"]
            self.assertEqual(app["signature"], "signature-" + edition)
            self.assertTrue(app["url"].endswith(f"/{self.tag}/{release.installer_name(self.tag, edition)}"))
        sums = (folder / "SHA256SUMS.txt").read_text("utf8").splitlines()
        self.assertEqual({line.split()[1] for line in sums}, names - {"SHA256SUMS.txt"})
        for line in sums:
            self.assertEqual(line.split()[0], digest(folder / line.split()[1]))
        sig = release.installer_name(self.tag, "lite") + ".sig"
        (folder / sig).write_text("  ")
        with self.assertRaises(ValueError):
            release.package(self.tag, folder, "owner/project")

    def test_windows_publication_does_not_require_or_upload_a_mac_build(self):
        for edition in release.EDITIONS:
            name = release.installer_name(self.tag, edition)
            (self.root / name).write_bytes(b"app")
            (self.root / (name + ".sig")).write_bytes(b"signature")
        (self.root / release.mac_archive(self.tag)).write_bytes(b"unrelated")
        uploaded = {}
        actions = []

        def fake_gh(command, *args):
            actions.append(command)
            if command == "list":
                return json.dumps([{"tagName": self.tag}])
            if command == "view":
                return json.dumps(dict(id=1, isDraft=True, isPrerelease=False, tagName=self.tag,
                                       assets=list(uploaded.values())))
            if command == "upload":
                for file in args[1:-1]:
                    uploaded[file.name] = dict(name=file.name, size=file.stat().st_size,
                                               digest="sha256:" + digest(file))
            elif command == "edit":
                self.assertEqual(args, (self.tag, "--draft=false", "--latest"))
            else:
                self.fail(command)

        with patch.dict(release.os.environ, GITHUB_REPOSITORY="owner/project"), patch.object(
            release, "gh", side_effect=fake_gh
        ), patch.object(release, "check_tag"):
            release.publish_windows(self.tag, self.root, "c" * 40)
        self.assertEqual(actions, ["list", "view", "upload", "view", "edit"])
        self.assertEqual(set(uploaded), set(release.outputs(self.tag, mac=False)))

    def test_mac_supplement_never_replaces_windows_or_promotes_an_old_release(self):
        folder = self.root / "release"
        folder.mkdir()
        archive = folder / release.mac_archive(self.tag)
        with zipfile.ZipFile(archive, "w") as app:
            app.writestr("asoul_vision.app/Contents/MacOS/asoul_vision", b"arm64")
            app.writestr("asoul_vision.app/Contents/Info.plist",
                         plistlib.dumps({"CFBundleShortVersionString": self.tag[1:]}))
        for edition in release.EDITIONS:
            installer = release.installer_name(self.tag, edition)
            (folder / installer).write_bytes(b"app")
            (folder / (installer + ".sig")).write_text("signature", "utf8")

        def asset(path):
            return dict(name=path.name, size=path.stat().st_size, digest="sha256:" + digest(path))

        remote = {p.name: asset(p) for p in release.package(self.tag, folder, "owner/project")}
        uploads = []

        def fake_gh(command, tag, *args):
            self.assertEqual(tag, self.tag)
            if command == "view":
                return json.dumps(dict(id=1, isDraft=False, isPrerelease=False,
                                       tagName=tag, assets=list(remote.values())))
            self.assertEqual(command, "upload")
            file = args[0]
            self.assertEqual(args[1:], ("--clobber",) if file.name == "SHA256SUMS.txt" else ())
            uploads.append(file.name)
            remote[file.name] = asset(file)

        with patch.object(release, "gh", side_effect=fake_gh), patch.object(release, "check_tag"):
            def attach():
                release.attach_mac(self.tag, folder, "c" * 40)

            missing = remote.pop("latest.json")
            with self.assertRaisesRegex(ValueError, "latest.json"):
                attach()
            remote["latest.json"] = missing
            attach()
            self.assertEqual(uploads, [archive.name, "SHA256SUMS.txt"])
            self.assertIn(digest(archive), (folder / "SHA256SUMS.txt").read_text("utf8"))
            uploads.clear()
            attach()
            self.assertFalse(uploads)
            del remote["SHA256SUMS.txt"]
            attach()
            self.assertEqual(uploads, ["SHA256SUMS.txt"])
            remote[archive.name]["digest"] = "sha256:" + "0" * 64
            with self.assertRaisesRegex(ValueError, "checksum"):
                attach()
            self.assertEqual(uploads, ["SHA256SUMS.txt"])

    def test_mac_rejects_wrong_version_and_retargeted_tag(self):
        archive = self.root / "wrong.zip"
        with zipfile.ZipFile(archive, "w") as app:
            app.writestr("asoul_vision.app/Contents/MacOS/asoul_vision", b"arm64")
            app.writestr("asoul_vision.app/Contents/Info.plist",
                         plistlib.dumps({"CFBundleShortVersionString": "0.0.0"}))
        with self.assertRaisesRegex(ValueError, "version"):
            release.check_mac(archive, self.tag)
        with patch.dict(release.os.environ, GITHUB_REPOSITORY="owner/project"), patch.object(
            release.subprocess, "check_output", return_value="a"*40
        ), self.assertRaisesRegex(ValueError, "commit"):
            release.check_tag(self.tag, "b"*40)

    def test_lite_trusts_installer_manifest_only(self):
        from asoul_vision import assets
        root = self.root / "runtime"
        bundled = root / "models"
        bundled.mkdir(parents=True)
        write_json(root / "edition.json", release.edition_info("lite"))
        write_json(bundled / "manifest.json", self.manifest)
        with patch.object(assets, "ROOT", root), patch.object(assets, "MODEL_DIR", self.source):
            self.assertEqual(assets.verify_models(self.source), self.manifest)
            (self.source / RESOURCES[0]).write_bytes(b"untrusted weights")
            write_manifest(self.source)
            with self.assertRaises(ValueError):
                assets.verify_models(self.source)
