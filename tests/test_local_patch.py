import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import update_check
import web_ui
from src.flow.recommendation_flow import RecommendationFlow, FlowStepStatus
from src.game_state.recommendation_adapter import adapt_action
from src.parser.recommendation_parser import RecommendationParser
from src.safety.recommendation_validator import RecommendationValidator
from tests.test_repeated_recommendation import RecordingController, frame, evidence


class LocalPatchTests(unittest.TestCase):
    def test_partial_save_preserves_other_fields(self):
        cfg = dict(name='demo#123', log_root='old', untouched=123)
        with patch.object(web_ui, 'load_config', return_value=cfg), \
                patch.object(web_ui, 'save_config') as save, \
                patch.object(web_ui, '_apply_constants'), patch.object(web_ui, '_log'):
            self.assertTrue(web_ui.api_save_config({'name': 'new#456'})['ok'])
            self.assertEqual('old', cfg['log_root'])
            self.assertTrue(web_ui.api_save_config({'log_root': ''})['ok'])
            save.assert_called_with(dict(name='new#456', log_root='', untouched=123))

    def test_new_phase_resets_feedback(self):
        ctx = dict(turn=15, instruction='old', raw=['old'], phase='我方出牌')
        with patch.object(web_ui, '_battle_ctx', ctx), \
                patch.object(web_ui.battle_record, 'classify', return_value={'kind':'phase', 'phase':'换牌'}), \
                patch.object(web_ui.battle_record, 'record'), \
                patch.object(web_ui.feedback, 'mark_success') as reset:
            web_ui._record_battle('SYS', '换牌')
            reset.assert_called_once()
            self.assertEqual({'phase': '换牌'}, ctx)

    def test_desktop_release_fallback(self):
        fetch = Mock(side_effect=[(403, ''), (200, '<link href="https://github.com/a/b/releases/tag/v2026.11.10"/>')])
        with patch.dict(os.environ, {'HS_UPDATE_REPO': ''}):
            result = update_check.fetch_latest(fetch)
        self.assertEqual('2026.11.10', result['latest'])
        self.assertEqual(update_check.DESKTOP_REPO, result['repo'])
        self.assertIn('api.github.com', fetch.call_args_list[0].args[0])

    def flow(self):
        self.active = SimpleNamespace(is_my_turn=True, game_num_turns_in_play=3)
        self.ended = SimpleNamespace(is_my_turn=False, game_num_turns_in_play=4)
        capture, reader = Mock(), Mock()
        capture.capture.return_value = frame('test', 'same')
        reader.read.side_effect = lambda get, crop: evidence(get().frame_id, '结束回合')
        reader.read_frame.return_value = evidence('test', '结束回合')
        return RecommendationFlow(capture, reader, RecommendationParser(),
                                  Mock(return_value=(self.active, 10)), adapt_action,
                                  RecommendationValidator(), RecordingController(),
                                  sleep=Mock(), clock=lambda: 1.0)

    def test_late_log_update_does_not_repeat_click(self):
        flow = self.flow()
        flow.state_supplier.side_effect = [(self.active, 10)] * 3 + [(self.ended, 11)]
        self.assertEqual(FlowStepStatus.EXECUTED, flow.run_player_turn_step().status)
        self.assertEqual(1, len(flow.controller.actions))
        self.assertEqual(1, flow.sleep.call_count)

    def test_unconfirmed_click_is_not_replayed_immediately(self):
        flow = self.flow()
        self.assertEqual('result_not_confirmed', flow.run_player_turn_step().diagnostics)
        self.assertEqual('waiting_result', flow.run_player_turn_step().diagnostics)
        self.assertEqual(1, len(flow.controller.actions))
        self.assertEqual(6, flow.sleep.call_count)
