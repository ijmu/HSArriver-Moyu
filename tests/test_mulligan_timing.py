import unittest
from unittest.mock import Mock, call, patch
from types import SimpleNamespace

import FSM_action
from src.flow.mulligan_flow import MulliganFlow, MulliganStatus
from src.ocr.stable_reader import OcrRejectedError
from src.recommendation_config import RecommendationConfig
from src.recommendation_models import ActionKind


class MulliganTimingTests(unittest.TestCase):
    def test_each_new_game_waits_ready_delay_before_mulligan_work(self):
        original_flow = FSM_action.auto_mulligan_flow
        original_config = FSM_action.recommendation_config
        original_generation = FSM_action.mulligan_delay_generation
        original_refresh = FSM_action.refresh_snapshot
        original_print = FSM_action.print_out
        self.enterContext(patch.object(FSM_action, "check_hearthstone_liveness"))
        self.enterContext(patch.object(FSM_action, "_mulligan_deadline", None))
        self.enterContext(patch.object(FSM_action, "_mulligan_input_started", False))
        original_manual_controller = FSM_action.manual_controller
        original_log_generation = FSM_action.log_state.game_generation
        elapsed = [0.0]

        def sleep(seconds):
            elapsed[0] += seconds

        try:
            # The per-game ready delay applies even if automation falls back
            # to the manual mulligan path.
            FSM_action.auto_mulligan_flow = None
            FSM_action.recommendation_config = RecommendationConfig()
            FSM_action.mulligan_delay_generation = None
            FSM_action.print_out = lambda: None
            self.enterContext(patch.object(FSM_action.shutdown_event, "wait", side_effect=sleep))
            FSM_action.manual_controller = SimpleNamespace(
                choose_mulligan=lambda _snapshot: (),
                mulligan_is_current=lambda _before, _after: False,
                output=lambda _message: None,
            )

            # Re-entering the same generation represents a same-game retry;
            # generation 102 represents the following game. Two distinct
            # generations each wait the configured ready delay once.
            expected = 2.0 * RecommendationConfig().mulligan_ready_delay_seconds
            for generation in (101, 101, 102):
                snapshots = iter((
                    SimpleNamespace(is_end=False,
                                    game_num_turns_in_play=0),
                    SimpleNamespace(is_end=False,
                                    game_num_turns_in_play=1),
                ))
                FSM_action.log_state.game_generation = generation
                FSM_action.refresh_snapshot = lambda: next(snapshots)

                result = FSM_action.ChoosingCardAction()

                self.assertEqual(FSM_action.FSM_BATTLING, result)

            self.assertEqual(expected, elapsed[0])
        finally:
            FSM_action.auto_mulligan_flow = original_flow
            FSM_action.recommendation_config = original_config
            FSM_action.mulligan_delay_generation = original_generation
            FSM_action.refresh_snapshot = original_refresh
            FSM_action.print_out = original_print
            FSM_action.manual_controller = original_manual_controller
            FSM_action.log_state.game_generation = original_log_generation

    def test_production_flow_uses_configured_mulligan_delays(self):
        names = (
            "auto_mulligan_flow",
            "recommendation_flow",
            "recommendation_config",
            "recommendation_capture",
            "mulligan_capture",
            "mulligan_wide_capture",
            "recommendation_parser",
            "recommendation_reader",
            "mulligan_reader",
            "recommendation_validator",
            "_mulligan_wide_mode",
            "_mulligan_wide_base",
            "_mulligan_wide_logged",
        )
        originals = {name: getattr(FSM_action, name) for name in names}
        try:
            # Pre-populate the expensive OCR collaborators: initialization
            # only needs to wire them into the production flow for this test.
            FSM_action.recommendation_parser = object()
            FSM_action.recommendation_reader = object()
            FSM_action.mulligan_reader = object()
            FSM_action.recommendation_validator = object()

            FSM_action.initialize_recommendation_automation()

            post_ocr = RecommendationConfig().mulligan_post_ocr_delay_seconds
            self.assertEqual(post_ocr, FSM_action.auto_mulligan_flow.first_delay)
            self.assertEqual(post_ocr, FSM_action.auto_mulligan_flow.retry_delay)
            # 换牌 OCR 用独立的大 ROI，回合推荐仍用小 ROI。
            self.assertEqual(
                FSM_action.recommendation_config.recommendation_roi,
                FSM_action.recommendation_capture.roi)
            # 截取区域在校准框基础上向上扩，避免第一行贴边被裁掉。
            self.assertEqual(
                FSM_action._mulligan_capture_roi(
                    FSM_action.recommendation_config),
                FSM_action.mulligan_capture.roi)
            self.assertNotEqual(
                FSM_action.recommendation_capture.roi,
                FSM_action.mulligan_capture.roi)
            # 常规区域读成空白时还有一块更大的兜底区域。
            self.assertEqual(
                FSM_action._mulligan_wide_roi(
                    FSM_action.recommendation_config),
                FSM_action.mulligan_wide_capture.roi)
        finally:
            for name, value in originals.items():
                setattr(FSM_action, name, value)

    def test_successful_ocr_clicks_without_an_additional_delay(self):
        cards = [
            SimpleNamespace(card_id=f"CARD_{index}", entity_id=str(index))
            for index in range(3)
        ]
        state = SimpleNamespace(
            my_hand_cards=cards,
            log_revision=8,
            is_end=False,
            game_num_turns_in_play=0,
        )
        action = SimpleNamespace(
            normalized_instruction="替换1号位卡牌",
            mulligan_slots=(1,),
        )
        elapsed = [0.0]

        class Executor:
            def replace_starting_card(self, _index, _count):
                pass

            def commit_choose_card(self):
                pass

            def cancel_click(self):
                pass

        flow = MulliganFlow(
            executor=Executor(),
            action_supplier=lambda: action,
            state_supplier=lambda: state,
            sleep=lambda seconds: elapsed.__setitem__(
                0, elapsed[0] + seconds),
        )

        result = flow.run()

        self.assertEqual(MulliganStatus.CONFIRMED, result.status)
        self.assertEqual(0.0, elapsed[0])


class MulliganSafetyTests(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.state = SimpleNamespace(
            is_end=False, game_num_turns_in_play=0, game_generation=101,
            my_hand_cards=[SimpleNamespace(card_id=str(i)) for i in range(3)])
        self.action = SimpleNamespace(normalized_instruction="替换", mulligan_slots=(1, 3))
        self.executor = Mock()
        self.button = Mock(return_value=True)
        self.event = Mock()
        self.event.is_set.return_value = False
        self.event.wait.side_effect = self.advance
        self.flow = MulliganFlow(
            self.executor, Mock(return_value=self.action), lambda: self.state,
            stopped=FSM_action._mulligan_stopped, sleep=FSM_action._wait_mulligan,
            confirm_ready=self.button)
        self.config = SimpleNamespace(mulligan_ready_delay_seconds=7,
                                      mulligan_retry_delay_seconds=5)
        self.deadline = int(FSM_action._MULLIGAN_TIMEOUT_SECONDS)
        self.enterContext(patch.multiple(
            FSM_action, time=SimpleNamespace(monotonic=lambda: self.now),
            log_state=self.state, refresh_snapshot=Mock(return_value=self.state),
            update_log_state=Mock(return_value=True), shutdown_event=self.event,
            check_hearthstone_liveness=Mock(), quitting_flag=False,
            manual_controller=Mock(), print_out=Mock(), warn_print=Mock(),
            error_print=Mock(), _liveness_alert=None,
            _report_mulligan_diagnostic=Mock(), _mulligan_deadline=None,
            _mulligan_input_started=False, mulligan_delay_generation=None,
            recommendation_config=self.config, auto_mulligan_flow=self.flow,
            confirm_button_present=self.button, click=Mock()))

    def advance(self, seconds):
        self.now += seconds
        self.assertLessEqual(self.now, self.deadline)
        return False

    def assert_timeout_stops(self):
        with self.assertRaises(SystemExit):
            FSM_action.ChoosingCardAction()
        self.assertTrue(FSM_action.quitting_flag)
        self.event.set.assert_called_once_with()
        self.assertIn("换牌等待超时", FSM_action._liveness_alert)
        FSM_action.error_print.assert_called_once()

    def test_deadline_rechecks_log_before_stopping(self):
        self.button.return_value = None
        def snapshot():
            if self.now == self.deadline:
                self.state.game_num_turns_in_play = 1
            return self.state
        FSM_action.refresh_snapshot.side_effect = snapshot
        self.assertEqual(FSM_action.FSM_BATTLING, FSM_action.ChoosingCardAction())
        self.assertEqual(self.deadline, self.now)
        self.event.set.assert_not_called()
        self.assertFalse(self.executor.mock_calls)

    def test_final_check_accepts_ended_game(self):
        self.state.is_end = True
        self.assertEqual(FSM_action.FSM_QUITTING_BATTLE, FSM_action._mulligan_timeout())
        FSM_action.refresh_snapshot.assert_called_once_with()
        self.event.set.assert_not_called()

    def test_final_check_unavailable_stops_with_alert(self):
        FSM_action.refresh_snapshot.side_effect = RuntimeError("log unavailable")
        with self.assertRaises(SystemExit):
            FSM_action._mulligan_timeout()
        FSM_action.refresh_snapshot.assert_called_once_with()
        self.event.set.assert_called_once_with()
        self.assertIn("无法读取对局状态", FSM_action._liveness_alert)

    def test_unknown_and_absent_never_click_and_retries_share_deadline(self):
        self.button.side_effect = [None, False] + [None] * 2000
        self.assert_timeout_stops()
        self.assertEqual(self.deadline, self.now)
        self.flow.action_supplier.assert_not_called()
        self.assertFalse(self.executor.mock_calls)
        self.assertGreater(FSM_action.check_hearthstone_liveness.call_count, 10)

    def test_unknown_after_ocr_never_clicks(self):
        self.button.return_value = None
        self.assertEqual("confirm_button_unknown", self.flow.run().diagnostics)
        self.assertFalse(self.executor.mock_calls)

    def test_submission_is_never_replayed_even_on_reentry(self):
        self.button.side_effect = [True, True, None, True]
        for _ in range(2):
            self.assert_timeout_stops()
        self.assertEqual(self.deadline, self.now)
        self.assertEqual(2, self.button.call_count)
        self.assertEqual([call.replace_starting_card(0, 3),
                          call.replace_starting_card(2, 3), call.commit_choose_card()],
                         self.executor.mock_calls)

    def test_partial_click_exception_waits_for_log_without_replaying(self):
        self.executor.replace_starting_card.side_effect = RuntimeError("uncertain")
        def start_turn():
            self.state.game_num_turns_in_play = 1
            return True
        FSM_action.update_log_state.side_effect = start_turn
        self.assertEqual(FSM_action.FSM_BATTLING, FSM_action.ChoosingCardAction())
        self.assertEqual([call.replace_starting_card(0, 3)], self.executor.mock_calls)

    def test_stop_during_ready_delay_clears_progress(self):
        self.event.wait.side_effect = None
        self.event.wait.return_value = True
        with self.assertRaises(SystemExit):
            FSM_action.ChoosingCardAction()
        self.button.assert_not_called()
        self.assertEqual(call("[SYS] 延时结束"), FSM_action.manual_controller.output.call_args)

    def test_liveness_stop_during_retry(self):
        self.button.return_value = False
        def check():
            if self.now >= 8:
                FSM_action.quitting_flag = True
        FSM_action.check_hearthstone_liveness.side_effect = check
        with self.assertRaises(SystemExit):
            FSM_action.ChoosingCardAction()
        self.assertEqual(8, self.now)
        self.assertFalse(self.executor.mock_calls)

    def test_stop_between_cards_skips_rest_and_commit(self):
        def stop(*args):
            self.event.is_set.return_value = True
        self.executor.replace_starting_card.side_effect = stop
        with self.assertRaises(SystemExit):
            FSM_action.ChoosingCardAction()
        self.assertEqual([call.replace_starting_card(0, 3)], self.executor.mock_calls)

    def test_wait_for_log_can_be_interrupted(self):
        self.event.wait.side_effect = None
        self.event.wait.return_value = True
        FSM_action.update_log_state.return_value = False
        with self.assertRaises(SystemExit):
            FSM_action.wait_for_log_update(start_revision=1)
        FSM_action.manual_controller.output.assert_not_called()

    def test_stop_while_waiting_after_submit(self):
        def stop():
            self.event.is_set.return_value = True
            return True
        FSM_action.update_log_state.side_effect = stop
        with self.assertRaises(SystemExit):
            FSM_action.ChoosingCardAction()
        self.executor.commit_choose_card.assert_called_once_with()

    def test_manual_submission_uses_remaining_time(self):
        from contextlib import nullcontext
        FSM_action.auto_mulligan_flow = None
        FSM_action.click.hearthstone_action_session.return_value = nullcontext()
        FSM_action.manual_controller.choose_mulligan.return_value = [0]
        self.state.my_hand_card_num = 3
        self.assert_timeout_stops()
        self.assertEqual(self.deadline, self.now)
        FSM_action.click.replace_starting_card.assert_called_once_with(0, 3)
        FSM_action.click.commit_choose_card.assert_called_once_with()

    def test_stopped_callback_after_delay_prevents_input(self):
        self.flow.first_delay = 1
        self.flow.stopped = lambda: self.now >= 1
        self.assertEqual("stopped", self.flow.run().diagnostics)
        self.assertFalse(self.executor.mock_calls)

    def test_post_ocr_delay_cannot_exceed_deadline(self):
        self.flow.first_delay = self.deadline + 10
        self.assert_timeout_stops()
        self.assertEqual(self.deadline, self.now)
        self.assertFalse(self.executor.mock_calls)


class MulliganWideRoiTests(unittest.TestCase):
    """常规区域读成空白时，兜底区域要把面板首行/水印一起框进来。"""

    def test_expands_beyond_the_narrow_capture(self):
        cfg = SimpleNamespace(mulligan_recommendation_roi=(7, 200, 278, 970),
                              desktop_size=(1920, 1080))
        self.assertEqual((0, 40, 342, 1010),
                         FSM_action._mulligan_wide_roi(cfg))

    def test_clamps_to_the_client_area(self):
        cfg = SimpleNamespace(mulligan_recommendation_roi=(2, 10, 1900, 1070),
                              desktop_size=(1920, 1080))
        self.assertEqual((0, 0, 1920, 1080),
                         FSM_action._mulligan_wide_roi(cfg))

    def test_falls_back_and_keeps_invalid_boxes(self):
        cfg = SimpleNamespace(recommendation_roi=(8, 97, 203, 397),
                              desktop_size=(1920, 1080))
        self.assertEqual((0, 0, 267, 437),
                         FSM_action._mulligan_wide_roi(cfg))
        broken = SimpleNamespace(mulligan_recommendation_roi=(7, 30, 278, 20))
        self.assertEqual((7, 30, 278, 20),
                         FSM_action._mulligan_wide_roi(broken))


class MulliganWideFallbackTests(unittest.TestCase):
    """空白面板只兜底一次：切到宽区域后同一局不再反复读窄区域。"""

    NAMES = (
        "auto_mulligan_flow", "recommendation_flow", "recommendation_config",
        "recommendation_capture", "mulligan_capture", "mulligan_wide_capture",
        "recommendation_parser", "recommendation_reader", "mulligan_reader",
        "recommendation_validator", "_mulligan_wide_mode",
        "_mulligan_wide_base", "_mulligan_wide_logged",
    )

    def setUp(self):
        self.originals = {name: getattr(FSM_action, name)
                          for name in self.NAMES}
        FSM_action.recommendation_parser = object()
        FSM_action.recommendation_reader = object()
        FSM_action.mulligan_reader = object()
        FSM_action.recommendation_validator = object()
        FSM_action.initialize_recommendation_automation()

    def tearDown(self):
        for name, value in self.originals.items():
            setattr(FSM_action, name, value)

    def _run(self, empty_panel=False, mode=False):
        seen = []

        def read(frame_supplier, crop):
            seen.append((frame_supplier(), crop))
            if empty_panel and len(seen) == 1:
                raise OcrRejectedError("recommendation_panel_empty")
            return object()

        reader = Mock()
        reader.read.side_effect = read
        narrow = Mock()
        narrow.capture.return_value = "narrow"
        narrow.crop_recommendation = "narrow-crop"
        wide = Mock()
        wide.capture.return_value = "wide"
        wide.crop_recommendation = "wide-crop"
        parser = Mock()
        parser.parse.return_value = SimpleNamespace(action=ActionKind.MULLIGAN)
        with (
            patch.multiple(
                FSM_action, mulligan_reader=reader,
                mulligan_capture=narrow, mulligan_wide_capture=wide,
                recommendation_parser=parser,
                log_state=SimpleNamespace(game_num_turns_in_play=0,
                                          revision=0),
                _mulligan_wide_mode=mode,
                _mulligan_wide_logged=False),
            patch.object(FSM_action.manual_controller, "output") as output,
        ):
            action = FSM_action.auto_mulligan_flow.action_supplier()
            mode_after = FSM_action._mulligan_wide_mode
        return action, reader, output, mode_after, seen

    def test_panel_empty_retries_once_with_the_wide_capture(self):
        action, reader, output, mode_after, seen = self._run(
            empty_panel=True)
        self.assertEqual(ActionKind.MULLIGAN, action.action)
        self.assertEqual(2, reader.read.call_count)
        self.assertEqual([("narrow", "narrow-crop"),
                          ("wide", "wide-crop")], seen)
        self.assertTrue(mode_after)
        output.assert_called_once()
        self.assertIn("扩大识别区域", output.call_args.args[0])

    def test_wide_mode_is_reused_without_reading_the_narrow_region(self):
        action, reader, output, mode_after, seen = self._run(mode=True)
        self.assertEqual(ActionKind.MULLIGAN, action.action)
        self.assertEqual([("wide", "wide-crop")], seen)
        self.assertTrue(mode_after)
        output.assert_not_called()

    def test_unstable_reading_does_not_switch_regions(self):
        seen = []

        def read(frame_supplier, crop):
            seen.append(frame_supplier())
            raise OcrRejectedError("recommendation_not_stable")

        reader = Mock()
        reader.read.side_effect = read
        wide = Mock()
        wide.capture.return_value = "wide"
        with (
            patch.multiple(
                FSM_action, mulligan_reader=reader,
                mulligan_capture=Mock(),
                mulligan_wide_capture=wide,
                recommendation_parser=Mock(),
                log_state=SimpleNamespace(game_num_turns_in_play=0,
                                          revision=0),
                _mulligan_wide_mode=False,
                _mulligan_wide_logged=False),
            patch.object(FSM_action.manual_controller, "output"),
        ):
            with self.assertRaises(OcrRejectedError):
                FSM_action.auto_mulligan_flow.action_supplier()
            self.assertFalse(FSM_action._mulligan_wide_mode)
        self.assertEqual(1, len(seen))
        wide.capture.assert_not_called()


class ConfirmButtonPollingTests(unittest.TestCase):
    """确认按钮晚出现时按 0.5s 补探，而不是白等完整 5s。"""

    def _wait(self, results, timeout=5.0, stopped=False, initial=None):
        clock = [0.0]
        calls = []

        def present():
            calls.append(clock[0])
            index = min(len(calls) - 1, len(results) - 1)
            return results[index]

        def sleep(seconds):
            clock[0] += seconds

        with patch.multiple(
            FSM_action,
            confirm_button_present=present,
            _mulligan_stopped=lambda: stopped,
            _wait_mulligan=sleep,
            time=SimpleNamespace(monotonic=lambda: clock[0]),
        ):
            ready = FSM_action._wait_for_confirm_button(timeout,
                                                        initial=initial)
        return ready, len(calls), clock[0]

    def test_returns_as_soon_as_the_button_appears(self):
        ready, calls, elapsed = self._wait([False, False, True])
        self.assertTrue(ready)
        self.assertEqual(3, calls)
        self.assertAlmostEqual(1.0, elapsed)

    def test_timeout_uses_the_full_but_no_longer_than_the_deadline(self):
        ready, calls, elapsed = self._wait([False], initial=False)
        self.assertFalse(ready)
        self.assertEqual(10, calls)
        self.assertAlmostEqual(5.0, elapsed)

    def test_already_visible_returns_without_any_extra_probe(self):
        ready, calls, elapsed = self._wait([True], initial=True)
        self.assertTrue(ready)
        self.assertEqual(0, calls)
        self.assertEqual(0.0, elapsed)

    def test_stopped_does_not_probe_or_wait(self):
        ready, calls, elapsed = self._wait([False], stopped=True,
                                           initial=False)
        self.assertFalse(ready)
        self.assertEqual(0, calls)
        self.assertEqual(0.0, elapsed)


class MulliganCaptureRoiTests(unittest.TestCase):
    """换牌建议第一行贴着面板上沿：截取时上扩，且不改用户校准值。"""

    def test_expands_top_without_touching_saved_config(self):
        cfg = SimpleNamespace(mulligan_recommendation_roi=(7, 200, 278, 970))
        self.assertEqual((7, 144, 278, 970), FSM_action._mulligan_capture_roi(cfg))
        self.assertEqual((7, 200, 278, 970), cfg.mulligan_recommendation_roi)

    def test_clamps_at_zero_and_keeps_invalid_boxes(self):
        high = SimpleNamespace(mulligan_recommendation_roi=(7, 30, 278, 970))
        self.assertEqual((7, 0, 278, 970), FSM_action._mulligan_capture_roi(high))
        broken = SimpleNamespace(mulligan_recommendation_roi=(7, 30, 278, 20))
        self.assertEqual((7, 30, 278, 20), FSM_action._mulligan_capture_roi(broken))

    def test_falls_back_to_battle_recommendation_roi(self):
        cfg = SimpleNamespace(recommendation_roi=(8, 97, 203, 397))
        self.assertEqual((8, 41, 203, 397), FSM_action._mulligan_capture_roi(cfg))


if __name__ == "__main__":
    unittest.main()
