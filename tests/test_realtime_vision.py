from __future__ import annotations

from pathlib import Path
import unittest

import cv2
import numpy as np

import realtime_vision as rv


FIXTURES = Path(__file__).resolve().parent / "fixtures"
K = np.array([[419.4333190917969, 0, 309.62164306640625], [0, 420.3666687011719, 188.40249633789062], [0, 0, 1.0]])


def read_image(filename):
    return cv2.imdecode(np.fromfile(str(FIXTURES / filename), dtype=np.uint8), cv2.IMREAD_COLOR)


class RealtimeVisionTests(unittest.TestCase):
    def test_live_home_frame_recovers_blue_top_pose(self):
        image = read_image("live-capture-01.jpg")
        self.assertIsNotNone(image)
        result = rv.detect_cube_pose(image, K)
        self.assertTrue(result.valid, result.reason)
        # 高饱和阈值去掉边缘混色后中心略移约1mm，仍与离线六点拟合一致到粗定位精度。
        np.testing.assert_allclose(result.top_center_mm, [-6.36, 36.64, 166.11], atol=0.15)
        self.assertLess(result.reprojection_rms_px, 1.0)
        self.assertEqual(len(result.quad_px), 4)

    def test_moved_cube_alignment_pixel_measurements(self):
        # 手工移动后的偏左画面、第一次底座修正后、最终居中画面。
        expectations = {
            "live-capture-07-retry-pregrasp.jpg": (-90.1, True),
            "live-capture-08-aligned.jpg": (-21.6, True),
            "live-capture-09-centered.jpg": (-1.2, True),
        }
        for filename, (expected_error, valid) in expectations.items():
            with self.subTest(filename=filename):
                result = rv.measure_centering(read_image(filename))
                self.assertEqual(result["valid"], valid)
                self.assertAlmostEqual(result["error_px"], expected_error, delta=1.5)
                self.assertEqual(result["target_x_px"], 365.0)
                self.assertEqual(result["target_y_px"], 340.5)
                # 三张实拍帧中蓝块质心始终比成功位置的 y 关系偏差不到3px。
                self.assertLess(abs(result["error_y_px"]), 3.0)

    def test_blank_frame_returns_invalid(self):
        result = rv.detect_cube_pose(np.zeros((400, 640, 3), dtype=np.uint8), K)
        self.assertFalse(result.valid)
        self.assertFalse(rv.measure_centering(np.zeros((400, 640, 3), dtype=np.uint8))["valid"])


if __name__ == "__main__":
    unittest.main()
