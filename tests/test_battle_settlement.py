"""战绩只在共同结算入口更新，屏幕、输入、日志增量均隔离。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import FSM_action as fsm
from log_state import Entity, LogState


def completed(result=None):
    state = LogState()
    state.flush()
    state.set_game_entity('1', Entity())
    state.game_entity.set_tag('STATE', 'COMPLETE')
    state.my_player_id = '1'
    state.add_player_entity('2', '1', Entity())
    if result:
        state.my_entity.set_tag('PLAYSTATE', result)
    return state


class BattleSettlementTests(unittest.TestCase):
    def setUp(self):
        self.state = completed('WON')
        self.enterContext(patch.multiple(
            fsm, log_state=self.state, game_count=0, win_count=0, concede_count=1,
            _last_scored_game=None, quitting_flag=False, stop_after_current_game=False,
            choose_hero_count=0, shutdown_event=Mock(is_set=Mock(return_value=False)),
            print_out=Mock(), info_print=Mock(), warn_print=Mock(), debug_print=Mock(),
            check_hearthstone_liveness=Mock(), update_log_state=Mock(),
            refresh_snapshot=Mock(return_value=SimpleNamespace(is_end=True)),
            start_button_present=Mock(return_value=False), click_post_game_point=Mock(),
            click_post_game_start=Mock(), click=Mock(), get_screen=Mock(),
        ))
        self.enterContext(patch.object(fsm.time, 'sleep'))
        fsm.get_screen.get_state.return_value = fsm.FSM_CHOOSING_HERO

    def score(self):
        return fsm.game_count, fsm.win_count, fsm.concede_count

    def test_mulligan_and_battle_reentry_count_once(self):
        for stage in (fsm.FSM_CHOOSING_CARD, fsm.FSM_BATTLING):
            end = fsm.FSM_dispatch(stage)
            self.assertEqual(end, fsm.FSM_QUITTING_BATTLE)
            self.assertEqual(fsm.FSM_dispatch(end), fsm.FSM_CHOOSING_HERO)
            self.assertEqual(self.score(), (1, 1, 1))
        fsm.update_log_state.assert_not_called()
        fsm.info_print.assert_called_once()

    def test_unfinished_log_is_reread_before_settling(self):
        """屏幕先到、日志还没写 COMPLETE：补读后仍要把胜负记上。"""
        self.state.game_entity.set_tag('STATE', 'PLAYING')
        self.state.my_entity.set_tag('PLAYSTATE', 'WON')

        def read():
            self.state.game_entity.set_tag('STATE', 'COMPLETE')

        fsm.update_log_state.side_effect = read

        fsm.QuittingBattle()

        self.assertEqual((1, 1, 1), self.score())
        fsm.update_log_state.assert_called_once()

    def test_unfinished_game_is_not_clicked_or_left(self):
        """日志确认还没结束时，结算点一下都不能点，回战斗循环继续等。"""
        self.state.game_entity.set_tag('STATE', 'PLAYING')

        self.assertEqual(fsm.FSM_BATTLING, fsm.QuittingBattle())

        fsm.click_post_game_point.assert_not_called()
        fsm.click_post_game_start.assert_not_called()
        fsm.get_screen.get_state.assert_not_called()

    def test_normal_loss_and_new_game_same_player_ids(self):
        self.state.my_entity.set_tag('PLAYSTATE', 'LOST')
        fsm.FSM_dispatch(fsm.Battling())
        self.assertEqual(self.score(), (1, 0, 1))
        self.state.game_generation += 1
        self.state.my_entity.set_tag('PLAYSTATE', 'WON')
        fsm.QuittingBattle()
        self.assertEqual(self.score(), (2, 1, 1))

    def test_missing_player_resolves_before_planned_stop(self):
        del self.state.entity_dict['2']
        def resolve():
            self.state.add_player_entity('2', '1', Entity())
            self.state.my_entity.set_tag('PLAYSTATE', 'WON')
        fsm.update_log_state.side_effect = resolve
        fsm.stop_after_current_game = True
        with self.assertRaises(SystemExit):
            fsm.QuittingBattle()
        self.assertEqual(self.score(), (1, 1, 1))
        fsm.get_screen.get_state.assert_not_called()

    def test_unknown_and_draw_do_not_inflate_losses(self):
        for result in ('0', 'PLAYING', 'TIED'):
            self.state.my_entity.set_tag('PLAYSTATE', result)
            fsm.QuittingBattle()
            self.assertEqual(self.score(), (0, 0, 1))
        self.assertNotIn('你输了', str(fsm.info_print.call_args_list))

    def test_late_result_during_cleanup_after_read_error(self):
        self.state.my_entity.set_tag('PLAYSTATE', 'PLAYING')
        fsm.get_screen.get_state.side_effect = ['', fsm.FSM_CHOOSING_HERO]
        def read():
            if fsm.update_log_state.call_count == 1:
                raise OSError('log unavailable')
            self.state.my_entity.set_tag('PLAYSTATE', 'WON')
        fsm.update_log_state.side_effect = read
        fsm.QuittingBattle()
        self.assertEqual(self.score(), (1, 1, 1))

    def test_refresh_cannot_attribute_next_game_to_previous_one(self):
        self.state.my_entity.set_tag('PLAYSTATE', '0')
        def next_game():
            self.state.game_generation += 1
            self.state.my_entity.set_tag('PLAYSTATE', 'WON')
        fsm.update_log_state.side_effect = next_game
        fsm.QuittingBattle()
        self.assertEqual(self.score(), (0, 0, 1))
        fsm.QuittingBattle()
        self.assertEqual(self.score(), (1, 1, 1))

    def test_resume_with_rebuilt_log_state_preserves_totals(self):
        fsm.QuittingBattle()
        fsm.log_state = completed('LOST')
        fsm.QuittingBattle()
        self.assertEqual(self.score(), (2, 1, 1))
