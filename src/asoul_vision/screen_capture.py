"""Capture one monitor by its physical desktop bounds."""

import ctypes
import os

import numpy as np
from PIL import ImageGrab

CAPTURE_ERRORS = (ImportError, OSError, RuntimeError, ValueError, getattr(ctypes, "COMError", OSError))


def matching_output(outputs, bounds):
    for device_index, device in enumerate(outputs):
        for output_index, output in enumerate(device):
            output.update_desc()
            rect = output.desc.DesktopCoordinates
            if output.attached_to_desktop and (rect.left, rect.top, rect.right, rect.bottom) == bounds:
                return device_index, output_index
    return None


class MonitorCapture:
    def __init__(self):
        self.bounds = None
        self.camera = None
        self.configured = False

    def configure(self, bounds):
        self.close()
        self.bounds = bounds
        self.configured = True
        if os.name != "nt":
            return
        try:
            import dxcam

            if bounds is None:
                self.camera = dxcam.create(output_color="RGB")
                return
            # DXcam 0.3 has no public coordinate lookup for its output indices.
            factory = getattr(dxcam, "__factory", None)
            match = matching_output(factory.outputs, bounds) if factory is not None else None
            if match is not None:
                self.camera = dxcam.create(device_idx=match[0], output_idx=match[1], output_color="RGB")
        except CAPTURE_ERRORS:
            self.camera = None

    def grab(self, bounds=None):
        if not self.configured or self.bounds != bounds:
            self.configure(bounds)
        if self.camera is not None:
            try:
                image = self.camera.grab(new_frame_only=False)
                if image is not None:
                    if bounds is None:
                        return image
                    left, top, right, bottom = bounds
                    if image.shape[:2] == (bottom - top, right - left):
                        return image
            except CAPTURE_ERRORS:
                self.close()
        fallback = ImageGrab.grab() if bounds is None else ImageGrab.grab(bbox=bounds, all_screens=True)
        return np.asarray(fallback.convert("RGB"))

    def close(self):
        self.configured = False
        if self.camera is not None:
            try:
                self.camera.release()
            except CAPTURE_ERRORS:
                pass
            finally:
                self.camera = None
