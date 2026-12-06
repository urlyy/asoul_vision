from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from src.screen_capture import MonitorCapture, matching_output


class MonitorCaptureTests(unittest.TestCase):
    def test_matches_the_secondary_output_by_signed_position_and_adapter(self):
        def output(left, top, right, bottom):
            region = SimpleNamespace(left=left, top=top, right=right, bottom=bottom)
            return SimpleNamespace(update_desc=Mock(), attached_to_desktop=True,
                                   desc=SimpleNamespace(DesktopCoordinates=region))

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
        with patch.object(capture, "configure", wraps=lambda bounds: setattr(capture, "bounds", bounds)), \
                patch("src.screen_capture.ImageGrab.grab", return_value=frame) as grab:
            image = capture.grab(left_screen)
        self.assertEqual(image.shape, (720, 1280, 3))
        grab.assert_called_once_with(bbox=left_screen, all_screens=True)
