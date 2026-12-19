"""Device selection tests without opening the user's webcam."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from cv2 import CAP_DSHOW, CAP_MSMF

from cameras import Camera, available_cameras, open_camera, selected_camera


def source(index, name, path):
    return SimpleNamespace(index=index, name=name, path=path)


class CameraTests(unittest.TestCase):
    @patch("cameras.cv2.VideoCapture")
    @patch("cameras._windows_name", side_effect=["", "Integrated Camera"])
    @patch("cameras.enumerate_cameras")
    def test_laptop_first_and_merged_by_device_path(self, scan, windows_name, capture):
        scan.side_effect = [
            [source(0, "External", "ext"), source(1, "USB webcam", "int#{first}")],
            [source(0, "USB webcam", "INT#{second}")],
        ]
        devices = available_cameras()
        self.assertEqual([d.name for d in devices], ["Laptop Camera", "External"])
        self.assertEqual(devices[0].sources, [(CAP_DSHOW, 1), (CAP_MSMF, 0)])
        self.assertIs(selected_camera(devices, None), devices[0])
        self.assertIs(selected_camera(devices, 0), devices[1])
        capture.assert_not_called()

    @patch("cameras.enumerate_cameras")
    def test_two_same_model_webcams_are_separate_choices(self, scan):
        scan.side_effect = [[source(0, "USB", "left"), source(1, "USB", "right")], []]
        devices = available_cameras()
        self.assertEqual([d.name for d in devices], ["USB", "USB (2)"])
        self.assertEqual(selected_camera(devices, "right").sources, [(CAP_DSHOW, 1)])

    @patch("cameras.cv2.VideoCapture")
    @patch("cameras.available_cameras")
    def test_missing_choice_never_opens_another_camera(self, devices, capture):
        devices.return_value = [Camera("builtin", "Laptop Camera", [(CAP_DSHOW, 0)])]
        with self.assertRaisesRegex(RuntimeError, "Connect a camera"):
            open_camera("removed")
        devices.return_value = []
        with self.assertRaises(RuntimeError):
            open_camera(None)
        capture.assert_not_called()

    @patch("cameras.cv2.VideoCapture")
    @patch("cameras.available_cameras")
    def test_resolves_new_index_and_falls_back_only_to_same_device(self, devices, capture):
        devices.return_value = [
            Camera("builtin", "Laptop Camera", [(CAP_DSHOW, 0)]),
            Camera("usb", "External", [(CAP_DSHOW, 2), (CAP_MSMF, 1)]),
        ]
        first, second = Mock(), Mock()
        first.isOpened.return_value = False
        second.isOpened.return_value = True
        capture.side_effect = [first, second]
        self.assertIs(open_camera("usb"), second)
        self.assertEqual(capture.call_args_list, [call(2, CAP_DSHOW), call(1, CAP_MSMF)])
        first.release.assert_called_once()
