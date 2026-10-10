import unittest
from unittest.mock import Mock,patch
from PIL import ImageDraw
from legion.defeat import defeat_screen,safe_revive
from legion.engine import Runner,RunError
from test_runner import fixture,config,Device,FastControl


class DefeatTests(unittest.TestCase):
    def test_revival_retries_enabled_mob_stop_before_same_boss(self):
        for enabled in (False,True):
            cfg=config();cfg['clear_mobs']=enabled
            runner=Runner(Device([fixture('ragmar-revived')]),cfg,FastControl())
            runner.defeat_pending=True;order=[]
            runner.restore_boss_panel=Mock(side_effect=lambda:order.append('panel'))
            runner.clear_approach=Mock(side_effect=lambda i:order.append(('clear',i)))
            runner.start_encounter=Mock(side_effect=lambda i:order.append(('go',i)))
            with patch('legion.engine.read_health',return_value=100):runner.resume_after_defeat(4)
            self.assertEqual(order,['panel',('clear',4),'panel',('go',4)] if enabled else ['panel',('go',4)])
            self.assertFalse(runner.defeat_pending)

    def test_safe_button_requires_enabled_left_button_and_safe_label(self):
        ready=fixture('defeat-ready')
        self.assertTrue(defeat_screen(ready))
        hit=safe_revive(ready)
        self.assertIsNotNone(hit);self.assertLess(hit.x,330)
        self.assertTrue(defeat_screen(fixture('defeat-countdown')))
        self.assertIsNone(safe_revive(fixture('defeat-countdown')))
        self.assertFalse(defeat_screen(fixture('ragmar-revived')))
        self.assertIsNone(safe_revive(fixture('ragmar-revived')))
        # The paid right button alone can never authorize revival.
        covered=ready.copy();ImageDraw.Draw(covered).rectangle((180,835,335,927),fill='black')
        self.assertIsNone(safe_revive(covered))

    def test_defeat_releases_movement_and_preserves_same_boss_retry(self):
        runner=Runner(Device([]),config(),FastControl());runner.held_joystick=Mock()
        with self.assertRaisesRegex(RunError,'boss 4'):
            runner.check_defeat(fixture('defeat-ready'),3)
        self.assertTrue(runner.defeat_pending);runner.held_joystick.release.assert_called_once()

    def test_safe_revive_is_rechecked_before_click_then_same_boss_restarts(self):
        ready=fixture('defeat-ready')
        runner=Runner(Device([ready,ready]),config(),FastControl());runner.defeat_pending=True
        with self.assertRaisesRegex(RunError,'Waiting for safe revival'):runner.resume_after_defeat(3)
        self.assertEqual(len(runner.adb.taps),1);self.assertLess(runner.adb.taps[0][0],330)
        self.assertTrue(runner.defeat_pending)
        runner.screen=Mock(return_value=fixture('ragmar-revived'))
        runner.restore_boss_panel=Mock();runner.start_encounter=Mock()
        with patch('legion.engine.read_health',return_value=100):runner.resume_after_defeat(3)
        runner.start_encounter.assert_called_once_with(3)
        self.assertFalse(runner.defeat_pending)

    def test_changed_or_countdown_screen_never_gets_a_revive_tap(self):
        for frames in ([fixture('defeat-countdown')],
                       [fixture('defeat-ready'),fixture('ragmar-revived')]):
            runner=Runner(Device(frames),config(),FastControl());runner.defeat_pending=True
            with self.assertRaises(RunError):runner.resume_after_defeat(3)
            self.assertEqual(runner.adb.taps,[])

    def test_defeat_is_recognized_even_with_avoidance_off(self):
        cfg=config();cfg['avoidance_mode']='Off'
        runner=Runner(Device([fixture('defeat-ready')]),cfg,FastControl())
        with self.assertRaisesRegex(RunError,'Character defeated at boss 4'):
            runner.wait_for_boss(3,None)
        self.assertTrue(runner.defeat_pending);self.assertEqual(runner.adb.taps,[])

    def test_missing_or_zero_health_cannot_restart_after_revival(self):
        for health in (None,0):
            runner=Runner(Device([fixture('ragmar-revived')]),config(),FastControl());runner.defeat_pending=True
            runner.start_encounter=Mock()
            with patch('legion.engine.read_health',return_value=health),self.assertRaises(RunError):
                runner.resume_after_defeat(3)
            runner.start_encounter.assert_not_called();self.assertTrue(runner.defeat_pending)
