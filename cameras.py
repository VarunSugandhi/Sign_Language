"""List Windows capture devices without opening a video stream."""
from dataclasses import dataclass, field

import cv2
from cv2_enumerate_cameras import enumerate_cameras


@dataclass
class Camera:
    key: str
    name: str
    sources: list[tuple[int, int]] = field(default_factory=list)


def _windows_name(path):
    """Windows may identify an integrated camera even when its driver just says USB."""
    if not path.startswith("\\\\?\\"):
        return ""
    import winreg
    instance = path[4:].replace("#", "\\")
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, "SYSTEM\\CurrentControlSet\\Enum\\" + instance) as key:
            return winreg.QueryValueEx(key, "FriendlyName")[0].split(";")[-1]
    except OSError:
        return ""


def available_cameras():
    devices = {}
    # A camera can have different indices in DirectShow and Media Foundation.
    # Match the Windows device path without the backend-specific interface GUID.
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        try:
            sources = enumerate_cameras(backend)
        except (OSError, RuntimeError, cv2.error):
            continue
        for source in sources:
            key = (source.path or "").casefold().split("#{")[0] or f"{backend}:{source.index}:{source.name}"
            if key not in devices:
                name = source.name or "Camera"
                description = f"{name} {_windows_name(key)}".casefold()
                if any(term in description for term in ("integrated camera", "integrated webcam",
                                                         "built-in", "builtin", "laptop camera",
                                                         "facetime", "hp truevision", "hp wide vision")):
                    name = "Laptop Camera"
                devices[key] = Camera(key, name)
            devices[key].sources.append((backend, source.index))

    cameras = sorted(devices.values(), key=lambda c: c.name != "Laptop Camera")
    used = set()
    for camera in cameras:
        base = camera.name
        number = 1
        while camera.name in used:
            number += 1
            camera.name = f"{base} ({number})"
        used.add(camera.name)
    return cameras


def selected_camera(cameras, selection):
    if selection is None:
        return cameras[0] if cameras else None
    if isinstance(selection, int):  # --camera command-line override
        return next((c for c in cameras if c.sources[0][1] == selection), None)
    return next((c for c in cameras if c.key == selection), None)


def open_camera(selection):
    camera = selected_camera(available_cameras(), selection)
    if camera is None:
        raise RuntimeError("Connect a camera or choose another one in Settings.")
    for backend, index in camera.sources:
        stream = cv2.VideoCapture(index, backend)
        if stream.isOpened():
            stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return stream
        stream.release()
    raise RuntimeError("Check webcam access in Windows and close other camera apps.")
