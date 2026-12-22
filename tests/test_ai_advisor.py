"""External LLM advisor tests: default-off, prompt building, JSON parsing, logging."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from manual_controller import ActionExecutionResult
from src.ai import advisor
from src.flow.recommendation_flow import FlowStepStatus, RecommendationFlow
from src.game_state.recommendation_adapter import adapt_action
from src.parser.recommendation_parser import RecommendationParser
from src.recommendation_models import ActionKind, FrameEvidence, OcrEvidence
from src.safety.recommendation_validator import RecommendationValidator


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class FakeState:
    game_num_turns_in_play = 5
    my_last_mana = 4
    my_total_mana = 5
    my_hand_cards = [
        SimpleNamespace(card_id="CS2_029", name="火球术", current_cost=4),
    ]
    oppo_hero = SimpleNamespace(card_id="HERO_08")

    def format_for_manual_control(self):
        return "回合: 5  法力: 4/5\n己方英雄: 法师 30\n手牌: 火球术"


class AdvisorConfigTests(unittest.TestCase):
    def test_default_config_is_disabled(self):
        config = advisor.load_config(Path("does-not-exist.json"))
        self.assertFalse(config.enabled)
        self.assertEqual(config.model, advisor.DEFAULTS["model"])
        self.assertEqual(config.timeout_seconds, 20.0)

    def test_config_is_read_from_ui_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ui_config.json"
            path.write_text(json.dumps({
                "ai_advisor": {
                    "enabled": True,
                    "base_url": "http://127.0.0.1:1234/v1",
                    "model": "test-model",
                    "timeout_seconds": 0.1,
                    "max_tokens": 99999,
                }
            }), encoding="utf-8")
            config = advisor.load_config(path)
        self.assertTrue(config.enabled)
        self.assertEqual(config.base_url, "http://127.0.0.1:1234/v1")
        self.assertEqual(config.model, "test-model")
        self.assertEqual(config.timeout_seconds, 1.0)  # clamped low
        self.assertEqual(config.max_tokens, 2000)  # clamped high


class AdvisorParsingTests(unittest.TestCase):
    def test_parse_plain_json(self):
        advice = advisor.parse_advice(
            '{"agree": false, "better_action": "结束回合", '
            '"reason": "场面失控", "confidence": 0.8}')
        self.assertFalse(advice["agree"])
        self.assertEqual(advice["better_action"], "结束回合")
        self.assertEqual(advice["confidence"], 0.8)

    def test_parse_code_fence_and_decision_alias(self):
        advice = advisor.parse_advice(
            "```json\n{\"decision\": \"agree\", \"reason\": \"合理\"}\n```")
        self.assertTrue(advice["agree"])
        self.assertEqual(advice["confidence"], 0.5)

    def test_parse_rejects_non_json(self):
        with self.assertRaises(ValueError):
            advisor.parse_advice("我觉得应该打脸")

    def test_parse_rejects_missing_agree(self):
        with self.assertRaises(ValueError):
            advisor.parse_advice('{"reason": "x"}')


class AdvisorObservationTests(unittest.TestCase):
    def test_observation_contains_state_hand_text_and_recommendation(self):
        text = advisor.build_observation(
            FakeState(), "打出1号位随从", raw_instruction="打出1号位随从\n放置于我方1号位")
        self.assertIn("回合: 5", text)
        self.assertIn("敌方职业: 法师", text)
        self.assertIn("火球术", text)
        self.assertIn("造成$6点伤害", text)
        self.assertIn("盒子当前推荐", text)
        self.assertIn("放置于我方1号位", text)

    def test_observation_survives_broken_state(self):
        class Broken:
            game_num_turns_in_play = 3

            def format_for_manual_control(self):
                raise RuntimeError("boom")

        text = advisor.build_observation(Broken(), "结束回合")
        self.assertIn("回合: 3", text)
        self.assertIn("结束回合", text)


class AdvisorWorkerTests(unittest.TestCase):
    def _wait_for_log(self, directory, timeout=2.0, count=1):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            files = list(Path(directory).glob("ai_advisor_*.jsonl"))
            if files:
                lines = files[0].read_text(encoding="utf-8").strip().splitlines()
                if len(lines) >= count:
                    return [json.loads(line) for line in lines]
            time.sleep(0.02)
        self.fail("advisor log not written in time")

    def test_disabled_does_nothing(self):
        config = advisor.AdvisorConfig(enabled=False)
        with tempfile.TemporaryDirectory() as tmp:
            engine = advisor.Advisor(config, logger=advisor.AdvisorLogger(tmp))
            engine.observe(FakeState(), "结束回合", turn=5)
            time.sleep(0.1)
            self.assertEqual(list(Path(tmp).glob("*.jsonl")), [])
            self.assertIsNone(engine._thread)

    def test_request_payload_and_log_record(self):
        captured = {}

        def opener(request, timeout):
            captured["url"] = request.full_url
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return FakeResponse({
                "choices": [{
                    "message": {
                        "content": '{"agree": false, "better_action": "结束回合", '
                                   '"reason": "场面失控", "confidence": 0.9}'
                    }
                }]
            })

        with tempfile.TemporaryDirectory() as tmp:
            config = advisor.AdvisorConfig(
                enabled=True, base_url="http://example.test/v1",
                model="test-model", timeout_seconds=3.0, log_dir=tmp)
            engine = advisor.Advisor(config, opener=opener)
            try:
                engine.observe(FakeState(), "打出1号位随从", turn=5)
                records = self._wait_for_log(tmp)
            finally:
                engine.close()

        self.assertEqual(len(records), 1)
        self.assertEqual(captured["url"], "http://example.test/v1/chat/completions")
        self.assertEqual(captured["payload"]["model"], "test-model")
        self.assertEqual(captured["timeout"], 3.0)
        self.assertIn("打出1号位随从",
                      captured["payload"]["messages"][-1]["content"])
        self.assertEqual(records[0]["turn"], 5)
        self.assertEqual(records[0]["advice"]["better_action"], "结束回合")
        self.assertNotIn("error", records[0])

    def test_same_turn_is_only_observed_once(self):
        calls = []

        def opener(request, timeout):
            calls.append(request.full_url)
            time.sleep(0.15)
            return FakeResponse({
                "choices": [{"message": {"content": '{"agree": true}'}}]
            })

        with tempfile.TemporaryDirectory() as tmp:
            config = advisor.AdvisorConfig(
                enabled=True, base_url="http://example.test/v1",
                model="test-model", timeout_seconds=3.0, log_dir=tmp)
            engine = advisor.Advisor(config, opener=opener)
            try:
                engine.observe(FakeState(), "打出1号位随从", turn=5)
                engine.observe(FakeState(), "打出2号位随从", turn=5)
                engine.observe(FakeState(), "结束回合", turn=6)
                records = self._wait_for_log(tmp, count=2)
            finally:
                engine.close()

        self.assertEqual(len(calls), 2)
        self.assertEqual([record["turn"] for record in records[:2]], [5, 6])

    def test_timeout_is_logged_not_raised(self):
        def opener(request, timeout):
            raise TimeoutError("model too slow")

        with tempfile.TemporaryDirectory() as tmp:
            config = advisor.AdvisorConfig(
                enabled=True, base_url="http://example.test/v1",
                model="test-model", timeout_seconds=1.0, log_dir=tmp)
            engine = advisor.Advisor(config, opener=opener)
            try:
                engine.observe(FakeState(), "结束回合", turn=9)
                records = self._wait_for_log(tmp)
            finally:
                engine.close()

        self.assertIn("TimeoutError", records[0]["error"])


class AdvisorFlowIntegrationTests(unittest.TestCase):
    """The flow must call the advisor once per turn without blocking execution."""

    @staticmethod
    def _frame(frame_id, exact_hash):
        return FrameEvidence(
            frame_id=frame_id, captured_at=0.0, desktop_size=(1920, 1080),
            dpi=96, window_handle=1, foreground=True,
            recommendation_roi=(7, 32, 278, 970), exact_hash=exact_hash,
            perceptual_hash="0" * 64, panel_visible=True)

    @staticmethod
    def _evidence(frame_id, text):
        return OcrEvidence(
            frame_id=frame_id, created_at=0.0, lines=(),
            normalized_text=text, confidence=0.90, backend="test",
            preprocessing="test")

    def test_execution_still_happens_and_advisor_is_notified(self):
        class Capture:
            def __init__(self):
                self.frames = iter((
                    self._frame("stable", "before"),
                    self._frame("current", "before"),
                    self._frame("after", "after"),
                ))

            @staticmethod
            def _frame(frame_id, exact_hash):
                return AdvisorFlowIntegrationTests._frame(frame_id, exact_hash)

            def capture(self, ocr_panel_ok=False):
                return next(self.frames)

            @staticmethod
            def crop_recommendation(current_frame):
                return current_frame

        class Reader:
            def __init__(self):
                self.read_count = 0

            def read(self, frame_supplier, _roi_supplier):
                current_frame = frame_supplier()
                self.read_count += 1
                text = "结束回合" if self.read_count == 1 else "等待对手操作"
                return AdvisorFlowIntegrationTests._evidence(
                    current_frame.frame_id, text)

            @staticmethod
            def read_frame(current_frame, _roi_supplier):
                return AdvisorFlowIntegrationTests._evidence(
                    current_frame.frame_id, "结束回合")

        class Controller:
            def __init__(self):
                self.actions = []

            def execute(self, action, _state):
                self.actions.append(action)
                return ActionExecutionResult(True, "executed")

        class RecordingAdvisor:
            enabled = True

            def __init__(self):
                self.calls = []

            def observe(self, state, instruction, raw_instruction="", turn=None):
                self.calls.append((instruction, turn))

        active = SimpleNamespace(is_my_turn=True, game_num_turns_in_play=3)
        ended = SimpleNamespace(is_my_turn=False, game_num_turns_in_play=4)
        states = iter(((active, 10), (active, 10), (ended, 11), (ended, 11)))
        controller = Controller()
        recording = RecordingAdvisor()
        flow = RecommendationFlow(
            capture=Capture(), reader=Reader(), parser=RecommendationParser(),
            state_supplier=lambda: next(states), adapter=adapt_action,
            validator=RecommendationValidator(), controller=controller,
            advisor=recording,
        )
        flow.waiting_instruction = "结束回合"
        flow.waiting_panel_hash = "0" * 64
        flow.waiting_turn_number = 3
        flow.waiting_action_kind = ActionKind.END_TURN

        result = flow.run_player_turn_step()

        self.assertEqual(FlowStepStatus.EXECUTED, result.status)
        self.assertEqual(1, len(controller.actions))
        self.assertEqual([("结束回合", 3)], recording.calls)


if __name__ == "__main__":
    unittest.main()
