import unittest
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
