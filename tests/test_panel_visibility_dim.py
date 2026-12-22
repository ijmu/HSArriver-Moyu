# -*- coding: utf-8 -*-
"""盒子面板可见性不能被系统/护眼工具的“调暗”误伤。

回归背景（2026-12-17 23:58 日志）：用户开着屏幕调暗工具，推荐 ROI 最亮只有
26、标准差 2.5，旧阈值 8 把面板判成“不在”，于是每条推荐都被
recommendation_panel 拒绝，整局一步都不点。
"""

import unittest

import numpy as np

from src.capture.desktop_capture import DesktopCapture


def _panel(size=(600, 225)):
    # BGR：上沿 45px 是盒子的暗红标题栏，下面是带内容的深色面板。
    image = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    image[:45] = (10, 8, 60)
    rng = np.random.default_rng(7)
    image[45:] = rng.integers(20, 80, size=(size[0] - 45, size[1], 3),
                              dtype=np.uint8)
    return image


class DimmedPanelVisibilityTests(unittest.TestCase):
    def test_normal_panel_is_visible(self):
        self.assertTrue(DesktopCapture._panel_is_visible(_panel()))

    def test_dimmed_panel_is_still_visible(self):
        dimmed = (_panel() * 0.08).astype(np.uint8)
        self.assertTrue(DesktopCapture._panel_is_visible(dimmed))

    def test_dark_noise_is_not_a_panel(self):
        noise = np.random.default_rng(3).integers(
            0, 20, size=(600, 225, 3), dtype=np.uint8)
        self.assertFalse(DesktopCapture._panel_is_visible(noise))

    def test_black_frame_is_not_a_panel(self):
        self.assertFalse(DesktopCapture._panel_is_visible(
            np.zeros((600, 225, 3), dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
