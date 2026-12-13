import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from asoul_vision.screen_capture import MonitorCapture, matching_output


class MonitorCaptureTests(unittest.TestCase):
    def test_primary_monitor_releases_failed_capture_and_reopens(self):
        capture = MonitorCapture()
        frame = Image.new("RGB", (20, 10))
        dxcam = Mock()
        dxcam.create.return_value.grab.side_effect = [RuntimeError(), None]
        with (
            patch("asoul_vision.screen_capture.os", SimpleNamespace(name="nt")),
            patch.dict("sys.modules", dxcam=dxcam),
            patch("asoul_vision.screen_capture.ImageGrab.grab", return_value=frame) as grab,
        ):
            for _ in range(2):
                self.assertEqual(capture.grab().shape, (10, 20, 3))
            capture.close()
        grab.assert_called_with()
        self.assertEqual(dxcam.create.call_count, 2)
        self.assertEqual(dxcam.create.return_value.release.call_count, 2)

    def test_matches_the_secondary_output_by_signed_position_and_adapter(self):
        def output(left, top, right, bottom):
            region = SimpleNamespace(left=left, top=top, right=right, bottom=bottom)
            return SimpleNamespace(
                update_desc=Mock(), attached_to_desktop=True, desc=SimpleNamespace(DesktopCoordinates=region)
            )

        primary = output(0, 0, 1920, 1080)
        secondary = output(-1920, 120, 0, 1200)
        outputs = [[primary], [secondary]]
        self.assertEqual(matching_output(outputs, (-1920, 120, 0, 1200)), (1, 0))
        self.assertEqual(matching_output(outputs, (0, 0, 1920, 1080)), (0, 0))
        self.assertIsNone(matching_output(outputs, (1920, 0, 3200, 720)))

    def test_fallback_preserves_secondary_bounds_and_local_pixel_dimensions(self):
        capture = MonitorCapture()
        left_screen = (-1280, -20, 0, 700)
        frame = Image.new("RGB", (1280, 720))
        with (
            patch.object(capture, "configure", wraps=lambda bounds: setattr(capture, "bounds", bounds)),
            patch("asoul_vision.screen_capture.ImageGrab.grab", return_value=frame) as grab,
        ):
            image = capture.grab(left_screen)
        self.assertEqual(image.shape, (720, 1280, 3))
        grab.assert_called_once_with(bbox=left_screen, all_screens=True)


class MacCaptureTests(unittest.TestCase):
    def setUp(self):
        self.sc = Mock()
        self.quartz = Mock()
        self.env = {}
        self.enterContext(patch.dict(
            "sys.modules", Quartz=self.quartz, ScreenCaptureKit=self.sc,
            objc=SimpleNamespace(autorelease_pool=nullcontext),
        ))
        self.enterContext(patch("asoul_vision.screen_capture.sys", SimpleNamespace(platform="darwin")))
        self.enterContext(patch(
            "asoul_vision.screen_capture.os",
            SimpleNamespace(name="posix", environ=self.env, getppid=lambda: 123),
        ))
        self.secondary = SimpleNamespace(frame=lambda: ((-2, -1), (2, 1)), width=lambda: 2, height=lambda: 1)
        self.primary = SimpleNamespace(frame=lambda: ((0, 0), (8, 6)), width=lambda: 8, height=lambda: 6)
        self.app = SimpleNamespace(processID=lambda: 123)
        self.content = SimpleNamespace(
            displays=lambda: [self.secondary, self.primary],
            applications=lambda: [self.app, SimpleNamespace(processID=lambda: 999)],
        )
        self.share = self.sc.SCShareableContent.getShareableContentWithCompletionHandler_
        self.share.side_effect = lambda reply: reply(self.content, None)
        self.exclude = self.sc.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_
        self.exclude.return_value.pointPixelScale.return_value = 2

    def test_permission_failure_never_falls_back_or_prompts_twice_in_desktop(self):
        self.quartz.CGPreflightScreenCaptureAccess.return_value = False
        self.quartz.CGRequestScreenCaptureAccess.return_value = False
        capture = MonitorCapture()
        with self.assertRaisesRegex(PermissionError, "隐私与安全性"):
            capture.grab()
        self.env["ZV_DESKTOP"] = "1"
        with self.assertRaises(PermissionError):
            capture.grab()
        self.quartz.CGRequestScreenCaptureAccess.assert_called_once()
        self.share.assert_not_called()

    def test_cli_targets_primary_and_does_not_exclude_terminal(self):
        self.quartz.CGPreflightScreenCaptureAccess.return_value = False
        self.quartz.CGRequestScreenCaptureAccess.return_value = True
        capture = MonitorCapture()
        capture.configure(None)
        self.exclude.assert_called_once_with(self.primary, [], [])
        with self.assertRaisesRegex(RuntimeError, "显示器"):
            capture.configure((1, 1, 3, 2))
        self.assertFalse(capture.configured)

    def test_retina_secondary_excludes_desktop_and_preserves_rgb_across_padded_rows(self):
        self.env["ZV_DESKTOP"] = "1"
        screenshot = self.sc.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_
        screenshot.side_effect = lambda _, config, reply: reply(object(), None)
        self.quartz.CGImageGetWidth.return_value = 4
        self.quartz.CGImageGetHeight.return_value = 2
        self.quartz.CGImageGetBytesPerRow.return_value = 24
        self.quartz.CGDataProviderCopyData.return_value = bytes(
            (1, 2, 3, 255) * 4 + (0,) * 8 + (4, 5, 6, 255) * 4 + (0,) * 8
        )
        capture = MonitorCapture()
        for _ in range(2):
            image = capture.grab((-2, -1, 0, 0))
            self.assertEqual(image.tolist(), [[[3, 2, 1]] * 4, [[6, 5, 4]] * 4])
        self.exclude.assert_called_once_with(self.secondary, [self.app], [])
        config = self.sc.SCStreamConfiguration.new.return_value
        config.setWidth_.assert_called_once_with(4)
        config.setHeight_.assert_called_once_with(2)
        capture.close()
        self.assertIsNone(capture.mac)
