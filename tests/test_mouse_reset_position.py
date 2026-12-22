"""鼠标复位点：复位必须落在安全位置，且只移动、不点击。

回归背景：旧的复位点 (480, 540) 每局结束后停在牌组选择界面第二行第一个卡组上，
复位后偶发误选中卡组；用户最终指定屏幕左上角 (70, 60) 作为待命点。

MOUSE_RESET_POS 是**客户区相对**坐标；落到屏幕上要经 click.left_click 同一条
换算（客户区尺寸 + 窗口偏移）。这里统一注入空映射，验证"客户区为基准"的取值；
换算本身由 test_display_mapping / test_starship_launch 覆盖。
"""

import unittest
from unittest.mock import patch

import click as hearthstone_click
import display_mapping

RESET = (70, 60)


class RecordingMouse:
    """只记录事件、不真的移动系统鼠标。"""

    def __init__(self):
        self.events = []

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


class MouseResetPositionTests(unittest.TestCase):
    def setUp(self):
        display_mapping.clear_mapping_cache()

    def tearDown(self):
        display_mapping.clear_mapping_cache()

    def test_reset_position_is_the_safe_spot(self):
        self.assertEqual(RESET, hearthstone_click.MOUSE_RESET_POS)

    def test_center_mouse_only_moves_the_pointer(self):
        mouse = RecordingMouse()

        with (
            patch.object(hearthstone_click, "Controller", return_value=mouse),
            patch.object(hearthstone_click, "_display_mapping", return_value=None),
        ):
            hearthstone_click.center_mouse()

        self.assertEqual([("position", RESET)], mouse.events)

    def test_center_mouse_follows_the_client_origin(self):
        """客户区在 (960,551) 时，待命点也要整体跟着偏移。"""
        mouse = RecordingMouse()
        mapping = display_mapping.DisplayMapping(
            hwnd=1, client=(0, 0, 1920, 1080),
            screen_left=960, screen_top=551)

        with (
            patch.object(hearthstone_click, "Controller", return_value=mouse),
            patch.object(hearthstone_click, "_display_mapping",
                         return_value=mapping),
        ):
            hearthstone_click.center_mouse()

        self.assertEqual([("position", (960 + 70, 551 + 60))], mouse.events)

    def test_park_mouse_moves_without_clicking(self):
        mouse = RecordingMouse()

        with (
            patch.object(hearthstone_click, "Controller", return_value=mouse),
            patch.object(hearthstone_click, "_display_mapping", return_value=None),
            patch.object(hearthstone_click.time, "sleep"),
        ):
            hearthstone_click.park_mouse()

        self.assertEqual([("position", RESET)], mouse.events)

    def test_action_session_parks_at_the_safe_spot(self):
        mouse = RecordingMouse()

        with (
            patch.object(hearthstone_click, "Controller", return_value=mouse),
            patch.object(hearthstone_click, "_display_mapping", return_value=None),
            patch.object(hearthstone_click.time, "sleep"),
        ):
            with hearthstone_click.hearthstone_action_session():
                pass

        self.assertEqual([("position", RESET)], mouse.events)


class TurnParkTests(unittest.TestCase):
    def setUp(self):
        click = hearthstone_click
        self.mouse = RecordingMouse()
        self.mapping = display_mapping.DisplayMapping(
            hwnd=7, client=(0, 0, 960, 540), screen_left=-1000, screen_top=60)
        self.enterContext(patch.object(click, "_turn_park", None))
        self.enterContext(patch.object(click, "_last_turn_park_box", None))
        self.enterContext(patch.object(click, "Controller", return_value=self.mouse))
        self.enterContext(patch.object(click, "get_HS_hwnd", return_value=7))
        self.enterContext(patch.object(click.win32gui, "IsIconic", return_value=False))
        self.focus = self.enterContext(patch.object(click.win32gui, "GetForegroundWindow", return_value=7))
        self.mapping_reader = self.enterContext(patch.object(click, "_display_mapping", return_value=self.mapping))
        self.hit = self.enterContext(patch.object(click, "point_targets_hearthstone", return_value=True))
        self.targets = self.enterContext(patch("screen_regions.calibration_targets", return_value=[]))
        self.enterContext(patch.object(click.time, "sleep"))
        self.stopped = False

    def begin(self):
        hearthstone_click.begin_turn_park(None, lambda: True, lambda: self.stopped)

    def test_skips_calibrated_box_and_reuses_next_area(self):
        click = hearthstone_click
        self.targets.return_value = [{"box": click._TURN_PARK_BOXES[0]}]
        with patch.object(click.random, "sample", return_value=click._TURN_PARK_BOXES),                 patch.object(click.random, "randint", side_effect=lambda a, b: a):
            self.begin()
        point = self.mapping.to_screen(*click._TURN_PARK_BOXES[1][:2])
        with click.hearthstone_action_session():
            pass
        self.assertEqual([("position", point)] * 2, self.mouse.events)
        self.targets.assert_called_once()
        self.focus.return_value = 9
        click.center_mouse()
        self.focus.return_value = 7
        self.stopped = True
        click.park_mouse()
        self.assertEqual(2, len(self.mouse.events))

    def test_no_unsafe_fallback(self):
        self.stopped = True
        self.begin()
        self.stopped = False
        self.focus.return_value = 0
        self.begin()
        self.focus.return_value = 7
        self.mapping_reader.return_value = None
        self.begin()
        self.mapping_reader.return_value = self.mapping
        self.targets.return_value = [{"box": (0, 0, 1920, 1080)}]
        self.begin()
        self.targets.return_value = []
        self.hit.return_value = False
        self.begin()
        hearthstone_click.park_mouse()
        self.assertEqual([], self.mouse.events)

    def test_focus_lost_during_selection(self):
        self.focus.side_effect = [7, 8]
        self.begin()
        self.assertEqual([], self.mouse.events)

    def test_parking_position_is_reported_once_per_turn(self):
        click = hearthstone_click
        with patch.object(click, "sys_print") as out:
            self.begin()
            click.center_mouse()
            click.center_mouse()
        texts = [call.args[0] for call in out.call_args_list
                 if call.args and "[鼠标]" in call.args[0]]
        self.assertEqual(1, len(texts))
        self.assertIn("等待位置", texts[0])

    def test_battle_step_moves_once_and_keeps_park_through_opponent_turn(self):
        from types import SimpleNamespace
        import FSM_action as fsm
        snapshot = SimpleNamespace(is_end=False, is_my_turn=True, game_num_turns_in_play=2)
        self.enterContext(patch.multiple(
            fsm, FSM_state=fsm.FSM_BATTLING, player_turn_delay_key=None,
            _concede_triggered=False, log_state=snapshot, recommendation_flow=None,
            recommendation_config=SimpleNamespace(pre_action_delay_seconds=0),
            shutdown_event=SimpleNamespace(is_set=lambda: False)))
        self.enterContext(patch.object(fsm, "refresh_snapshot", return_value=snapshot))
        for name in ("_maybe_surrender_by_rules", "_maybe_concede", "_sleep_with_delay",
                     "_report_automation_diagnostic", "run_manual_battle_step", "_human_like_opponent_minions"):
            self.enterContext(patch.object(fsm, name, return_value=None))
        self.enterContext(patch.object(fsm.manual_controller, "output"))
        fsm.run_automatic_battle_step()
        fsm.run_automatic_battle_step()
        self.assertEqual(1, len(self.mouse.events))
        snapshot.is_my_turn = False
        fsm.run_automatic_battle_step()
        # 对手回合不再清掉待命点：鼠标留在本回合选好的自然位置，而不是回左上角。
        hearthstone_click.center_mouse()
        self.assertEqual(2, len(self.mouse.events))
        snapshot.is_my_turn = True
        fsm.run_automatic_battle_step()
        self.assertEqual(3, len(self.mouse.events))
        # 对局结束才恢复普通复位点（结算/选卡组界面不能停在牌桌上）。
        snapshot.is_end = True
        fsm.run_automatic_battle_step()
        hearthstone_click.center_mouse()
        reset = ("position", self.mapping.to_screen(*RESET))
        self.assertEqual(4, len(self.mouse.events))
        self.assertEqual(reset, self.mouse.events[-1])

    def test_park_zones_are_board_first_not_only_corners(self):
        """旧版只有左上/左下/右下四个角；现在至少有 3 个区域在牌桌中部。"""
        middle = [box for box in hearthstone_click._TURN_PARK_BOXES
                  if box[0] >= 500 and box[2] <= 1550 and box[1] >= 150]
        self.assertGreaterEqual(len(middle), 3)

    def test_park_moves_in_small_steps_when_position_is_readable(self):
        class PositionMouse(RecordingMouse):
            @property
            def position(self):
                return (100, 100)

            @position.setter
            def position(self, value):
                self.events.append(("position", value))

        mouse = PositionMouse()
        with (
            patch.object(hearthstone_click, "Controller", return_value=mouse),
            patch.object(hearthstone_click.time, "sleep"),
        ):
            self.begin()
        park = hearthstone_click._turn_park
        self.assertIsNotNone(park.point)
        self.assertGreater(len(mouse.events), 1)
        self.assertEqual(("position", self.mapping.to_screen(*park.point)),
                         mouse.events[-1])


class PostGameClickPointTests(unittest.TestCase):
    """每局结束的推进点击：**屏幕中间那两个点**，不点右边。

    回归背景：结算界面要点好几下才会出现「开始」按钮。用户口径是每轮点中间那两下
    ——`(1100,820)`（奇怪的错误提示）+ `(960,650)`（断线时取消），也就是
    `commit_error_report()` 用的两个位置；右边那些辅助点会被右上角日志浮窗吃掉，
    也可能误点到下一屏。第三个点（「开始」按钮正中心）留给收尾。
    """

    def test_two_middle_points_are_clicked_each_round(self):
        import FSM_action

        calls = []

        with (
            patch.object(hearthstone_click, "left_click",
                         side_effect=lambda *a: calls.append(a)),
            patch.object(hearthstone_click, "cancel_click",
                         side_effect=lambda: calls.append("cancel")),
            patch.object(hearthstone_click, "test_click",
                         side_effect=lambda: calls.append("test")),
        ):
            FSM_action.click_post_game_point()

        self.assertEqual([(1100, 820), (960, 650)], calls)
        self.assertEqual(((1100, 820), (960, 650)),
                         hearthstone_click.ERROR_REPORT_POINTS)


if __name__ == "__main__":
    unittest.main()
