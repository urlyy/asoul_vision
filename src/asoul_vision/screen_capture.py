"""Capture a monitor by its desktop bounds (macOS points, Windows pixels)."""

import ctypes
import os
import sys
from concurrent.futures import Future

import numpy as np
from PIL import ImageGrab

CAPTURE_ERRORS = (ImportError, OSError, RuntimeError, ValueError, getattr(ctypes, "COMError", OSError))
MAC_PERMISSION = (
    "请在「系统设置 → 隐私与安全性 → 屏幕与系统音频录制」中允许当前应用录制屏幕，"
    "然后重新启动应用或终端。"
)


def matching_output(outputs, bounds):
    for device_index, device in enumerate(outputs):
        for output_index, output in enumerate(device):
            output.update_desc()
            rect = output.desc.DesktopCoordinates
            if output.attached_to_desktop and (rect.left, rect.top, rect.right, rect.bottom) == bounds:
                return device_index, output_index
    return None


def _mac_result(request, *args):
    """Wait for one ScreenCaptureKit callback without blocking the worker indefinitely."""
    import ScreenCaptureKit as sc

    reply = Future()
    request(*args, lambda value, error: reply.set_result((value, error)))
    try:
        value, error = reply.result(timeout=10)
    except TimeoutError as exc:
        raise TimeoutError("等待 macOS 屏幕采集超时") from exc
    if error is not None:
        if error.code() == sc.SCStreamErrorUserDeclined:
            raise PermissionError(MAC_PERMISSION)
        raise RuntimeError(f"屏幕采集失败：{error.localizedDescription()}")
    if value is None:
        raise RuntimeError("macOS 未返回屏幕画面")
    return value


def _mac_display(content, bounds):
    for display in content.displays():
        (x, y), (width, height) = display.frame()
        if bounds is None:
            if (x, y) == (0, 0):
                return display
        elif (x, y, x + width, y + height) == bounds:
            return display
    raise RuntimeError("所选显示器已断开或分辨率已更改")


class _MacCapture:
    def __init__(self, bounds):
        import Quartz
        import ScreenCaptureKit as sc

        if not hasattr(sc, "SCScreenshotManager"):
            raise RuntimeError("屏幕识别需要 macOS 14 或更高版本")
        desktop = os.environ.get("ZV_DESKTOP") == "1"
        # The desktop app requests permission before launching this worker.
        if not Quartz.CGPreflightScreenCaptureAccess():
            if desktop or not Quartz.CGRequestScreenCaptureAccess():
                raise PermissionError(MAC_PERMISSION)
        content = _mac_result(sc.SCShareableContent.getShareableContentWithCompletionHandler_)
        display = _mac_display(content, bounds)
        excluded = []
        if desktop:
            # Filter the app even before its overlay is shown for the first time.
            excluded = [app for app in content.applications() if app.processID() == os.getppid()]
        self.filter = sc.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(
            display, excluded, []
        )
        scale = self.filter.pointPixelScale()
        self.config = sc.SCStreamConfiguration.new()
        self.config.setWidth_(round(display.width() * scale))
        self.config.setHeight_(round(display.height() * scale))
        self.config.setPixelFormat_(Quartz.kCVPixelFormatType_32BGRA)
        self.config.setShowsCursor_(False)

    def grab(self):
        import cv2
        import objc
        import Quartz
        import ScreenCaptureKit as sc

        with objc.autorelease_pool():
            image = _mac_result(
                sc.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_,
                self.filter, self.config,
            )
            data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
            bgra = np.ndarray(
                (Quartz.CGImageGetHeight(image), Quartz.CGImageGetWidth(image), 4),
                dtype=np.uint8, buffer=data, strides=(Quartz.CGImageGetBytesPerRow(image), 4, 1),
            )
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGB)


class MonitorCapture:
    def __init__(self):
        self.bounds = None
        self.camera = None
        self.mac = None
        self.configured = False

    def configure(self, bounds):
        self.close()
        self.bounds = bounds
        if os.name != "nt" and sys.platform == "darwin":
            self.mac = _MacCapture(bounds)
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
        if self.mac is not None:
            return self.mac.grab()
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
        self.mac = None
        if self.camera is not None:
            try:
                self.camera.release()
            except CAPTURE_ERRORS:
                pass
            finally:
                self.camera = None
