# -*- coding: utf-8 -*-
"""手牌点击必须等牌扇展开动画结束再按下。

回归背景（2026-12-17 晚间日志）：10 张满手牌时盒子写「打出1号位法术」，
鼠标点到 (647, 1000) 却选中了第二张牌，之后 result_not_confirmed 连续
重试 5~7 次、空转 70 秒。原因是鼠标进入手牌区后炉石会把整把牌扇抬起/
展开，最左边那张位移最大；原来的 0.1s 延时在动画中途就按下了。卡位表是
按展开后的位置量的，所以修复只加等待、不改坐标。
"""

import unittest
from unittest.mock import patch

import click as hearthstone_click


class HandClickSettleTests(unittest.TestCase):
    def setUp(self):
        self.events = []

        class Mouse:
            @property
            def position(self):
                return None

            @position.setter
            def position(self, value):
                self.events.append(("position", value))

            def press(self, button):
                self.events.append(("press", button))

            def release(self, button):
                self.events.append(("release", button))

        mouse = Mouse()
        mouse.events = self.events

        def fake_sleep(seconds):
            self.events.append(("sleep", float(seconds)))

        self.enterContext(patch.object(
            hearthstone_click, "Controller", return_value=mouse))
        self.enterContext(patch.object(
            hearthstone_click, "get_HS_hwnd", return_value=0))
        self.enterContext(patch.object(
            hearthstone_click, "_display_mapping", return_value=None))
        self.enterContext(patch.object(
            hearthstone_click.time, "sleep", fake_sleep))

    def test_choose_card_waits_for_the_hand_fan_to_expand(self):
        hearthstone_click.choose_card(0, 10)

        press = next(i for i, event in enumerate(self.events)
                     if event[0] == "press")
        positions = [i for i, event in enumerate(self.events[:press])
                     if event[0] == "position"]
        self.assertTrue(positions, "点击前必须先把手移到卡位")
        sleeps = [event[1] for event in self.events[positions[-1] + 1:press]
                  if event[0] == "sleep"]
        self.assertTrue(sleeps, "移动和按下之间必须有展开等待")
        self.assertGreaterEqual(
            sleeps[-1], hearthstone_click.HAND_CLICK_SETTLE * 0.9)
        # 10 张手牌的第 1 个卡位取表里的 630（left_click 有 ±3px 抖动），
        # 不再贴着和第二张的交界。
        x = self.events[positions[-1]][1][0]
        self.assertLessEqual(
            abs(x - hearthstone_click.HAND_CARD_X[10][0]), 3)

    def test_ordinary_click_does_not_get_the_hand_delay(self):
        hearthstone_click.left_click(960, 500)

        press = next(i for i, event in enumerate(self.events)
                     if event[0] == "press")
        positions = [i for i, event in enumerate(self.events[:press])
                     if event[0] == "position"]
        sleeps = [event[1] for event in self.events[positions[-1] + 1:press]
                  if event[0] == "sleep"]
        self.assertTrue(sleeps)
        self.assertLess(sleeps[-1], 0.2)


if __name__ == "__main__":
    unittest.main()
