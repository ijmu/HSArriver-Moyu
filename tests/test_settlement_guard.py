import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import FSM_action as fsm
import web_ui
from src.ocr.stable_reader import OcrRejectedError, StableRecommendationReader


class SettlementRoutingTests(unittest.TestCase):
    def _state(self, **over):
        values = dict(available=True, is_end=True, game_entity_id=1,
                      game_generation=7, game_num_turns_in_play=12)
        values.update(over)
        return SimpleNamespace(**values)

    def test_settlement_screen_misread_as_battle_returns_to_settlement(self):
        with (
            patch.object(fsm.get_screen, "test_hs_available", return_value=True),
            patch.object(fsm.get_screen, "get_state", return_value=fsm.FSM_BATTLING),
            patch.object(fsm.time, "sleep"),
            patch.object(fsm, "print_out"),
            patch.object(fsm, "update_log_state"),
            patch.object(fsm.manual_controller, "output"),
            patch.multiple(fsm, log_state=self._state(),
                           _post_game_failed_generation=None),
        ):
            self.assertEqual(fsm.FSM_QUITTING_BATTLE, fsm.HandleErrorAction())

    def test_failed_settlement_does_not_reenter_forever(self):
        stop = Mock()
        with (
            patch.object(fsm.get_screen, "test_hs_available", return_value=True),
            patch.object(fsm.get_screen, "get_state", return_value=fsm.FSM_BATTLING),
            patch.object(fsm.time, "sleep"),
            patch.object(fsm, "print_out"),
            patch.object(fsm, "update_log_state"),
            patch.object(fsm.manual_controller, "output"),
            patch.object(fsm, "warn_print"),
            patch.object(fsm, "_stop_automation_silent", stop),
            patch.object(fsm, "_post_game_capture", return_value=None),
            patch.multiple(fsm, log_state=self._state(),
                           _post_game_failed_generation=7),
        ):
            with self.assertRaises(SystemExit):
                fsm.HandleErrorAction()
        stop.assert_called_once()

    def test_failed_settlement_misread_as_mulligan_still_stops(self):
        """结算界面若命中换牌的灰色判定点，也不能借 CHOOSING_CARD 再来一轮。"""
        stop = Mock()
        with (
            patch.object(fsm.get_screen, "test_hs_available", return_value=True),
            patch.object(fsm.get_screen, "get_state",
                         return_value=fsm.FSM_CHOOSING_CARD),
            patch.object(fsm.time, "sleep"),
            patch.object(fsm, "print_out"),
            patch.object(fsm, "update_log_state"),
            patch.object(fsm.manual_controller, "output"),
            patch.object(fsm, "warn_print"),
            patch.object(fsm, "_stop_automation_silent", stop),
            patch.object(fsm, "_post_game_capture", return_value=None),
            patch.multiple(fsm, log_state=self._state(),
                           _post_game_failed_generation=7),
        ):
            with self.assertRaises(SystemExit):
                fsm.HandleErrorAction()
        stop.assert_called_once()

    def test_settlement_has_a_single_time_budget(self):
        stop = Mock()
        with (
            patch.object(fsm.time, "sleep"),
            patch.object(fsm.time, "monotonic", side_effect=[0.0, 999.0]),
            patch.object(fsm, "print_out"),
            patch.object(fsm, "_settle_battle", return_value=True),
            patch.object(fsm, "warn_print"),
            patch.object(fsm, "_stop_automation_silent", stop),
            patch.object(fsm, "_post_game_capture", return_value=None),
            patch.multiple(fsm, log_state=SimpleNamespace(
                game_generation=3, game_entity_id=9)),
        ):
            with self.assertRaises(SystemExit):
                fsm.QuittingBattle()
        stop.assert_called_once()


class EmptyPanelTests(unittest.TestCase):
    def test_filtered_text_only_is_reported_as_empty_panel(self):
        class EmptyReader(StableRecommendationReader):
            def _read_candidate(self, frame, roi_supplier, **kwargs):
                self.last_diagnostics.setdefault("candidates", []).append(
                    {"reason": "filtered_text", "raw_text": "该功能由网易炉石盒子提供"})
                return None

        config = SimpleNamespace(max_attempts=2, retry_interval_seconds=0,
                                 min_ocr_confidence=0.7, stable_frames=2)
        reader = EmptyReader(config, backend=None, sleep=lambda _: None)
        with self.assertRaises(OcrRejectedError) as caught:
            reader.read(lambda: SimpleNamespace(frame_id="f"), lambda _: None)
        self.assertEqual("recommendation_panel_empty", str(caught.exception))


class DuplicateAlertTests(unittest.TestCase):
    def test_same_alert_from_two_channels_is_recorded_once(self):
        with (
            patch.object(web_ui.battle_record, "classify",
                         return_value={"kind": "error"}),
            patch.object(web_ui.battle_record, "record"),
            patch.object(web_ui.feedback, "note_event") as note,
        ):
            web_ui._last_battle_event.update(signature="", at=0.0)
            web_ui._record_battle("ERROR", "⚠️ 炉石疑似无响应：Power.log 已 415s 没有新内容")
            web_ui._record_battle("SYS", "[SYS] ⚠️ 炉石疑似无响应：Power.log 已 415s 没有新内容")
        self.assertEqual(1, note.call_count)

    def test_signature_strips_inner_prefixes(self):
        self.assertEqual(
            "⚠️ 同一句",
            web_ui._battle_event_signature("[SYS] [13:34:01 ERROR] ⚠️ 同一句"))


if __name__ == "__main__":
    unittest.main()
