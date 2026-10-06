import unittest
from unittest.mock import Mock,patch
import time
import numpy as np
from PIL import ImageDraw
from legion.combat_panel import PanelPolicy, enemy_bars, boss_bar, control, dungeon_visible, template
from legion.avoidance import world_mask
from legion.navigation import registration_mask
from legion.engine import Runner,Stopped,RunError
from test_runner import config,Device,FastControl,fixture
from test_avoidance import scene,PANEL


class CombatPanelTests(unittest.TestCase):
    def test_stale_red_objects_cannot_keep_list_hidden_after_boss_bar_disappears(self):
        policy=PanelPolicy()
        policy.update(4,10,boss=True)
        self.assertEqual(policy.update(4,10.1,boss=True),'collapse')
        policy.changed(True,10.1)
        for t in (11,11.7,12.4):self.assertIsNone(policy.update(4,t,boss=False))
        self.assertEqual(policy.update(4,12.5,boss=False),'expand')
        policy.changed(False,12.5)
        self.assertFalse(policy.boss_seen)

    def test_boss_bar_return_resets_absence_and_blocks_panel_reopening(self):
        policy=PanelPolicy();policy.update(1,10,boss=True);policy.changed(True,10)
        self.assertIsNone(policy.update(4,11,boss=False))
        self.assertIsNone(policy.update(4,12.4,boss=True))
        self.assertIsNone(policy.update(4,13,boss=False))
        self.assertIsNone(policy.update(4,14.4,boss=False))
        self.assertEqual(policy.update(4,14.5,boss=False),'expand')

    def test_unseen_boss_still_uses_approach_enemy_bars(self):
        policy=PanelPolicy();policy.changed(True,10)
        self.assertIsNone(policy.update(1,11,boss=False))
        self.assertIsNone(policy.update(1,30,boss=False))
        self.assertIsNone(policy.update(0,31,boss=False))
        self.assertEqual(policy.update(0,32.5,boss=False),'expand')

    def test_combat_guard_checks_expected_control_and_rechecks_changed_state(self):
        runner=Runner(Device([scene()]),config(),FastControl())
        runner.ensure_dungeon_screen=Mock()
        image=scene()
        with patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.panel_control',return_value=object()) as locate:
            runner.ensure_combat_screen(image)
            self.assertEqual([call.args[2] for call in locate.call_args_list],['collapse'])
            runner.ensure_dungeon_screen.assert_called_once_with(image)
        with patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.panel_control',side_effect=[None,object()]) as locate:
            runner.ensure_combat_screen(image)
            self.assertEqual([call.args[2] for call in locate.call_args_list],['collapse','expand'])
            self.assertTrue(runner.panel_policy.hidden)
        with patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.panel_control',return_value=None):
            with self.assertRaises(RunError):runner.ensure_combat_screen(image)

    def test_panel_stays_hidden_through_long_fights_and_brief_bar_occlusion(self):
        p=PanelPolicy()
        self.assertIsNone(p.update(0,0));self.assertIsNone(p.update(1,1))
        self.assertEqual(p.update(1,1.1),'collapse');p.changed(True,1.1)
        self.assertIsNone(p.update(0,2));self.assertIsNone(p.update(0,2.4))
        self.assertIsNone(p.update(0,2.8))
        self.assertEqual(p.update(0,3.6),'expand')
        p.changed(False,2.8)
        self.assertIsNone(p.update(1,3));self.assertIsNone(p.update(1,4))
        self.assertEqual(p.update(1,5),'collapse');p.changed(True,5)
        self.assertIsNone(p.update(1,17))
        self.assertIsNone(p.update(1,120))
        self.assertIsNone(p.update(0,121))
        self.assertIsNone(p.update(1,122))

    def test_top_boss_bar_keeps_combat_visible_when_world_bars_are_covered(self):
        image=scene();draw=ImageDraw.Draw(image)
        self.assertFalse(boss_bar(image))
        draw.rectangle((110,171,360,187),fill=(205,30,40))
        self.assertTrue(boss_bar(image))
        self.assertEqual(enemy_bars(image),0)
        self.assertFalse(boss_bar(scene('circle')))

    def test_hidden_panel_exposes_floor_but_keeps_auto_and_minimap_excluded(self):
        for mask in (world_mask,registration_mask):
            before=mask((780,1387),PANEL);after=mask((780,1387),None)
            self.assertFalse(before[900,250]);self.assertTrue(after[900,250])
            self.assertFalse(after[900,680]);self.assertFalse(after[400,690])

    def test_enemy_bars_ignore_target_rings_ally_bars_and_warning_fill(self):
        image=scene('small-ring');draw=ImageDraw.Draw(image)
        draw.rectangle((400,510,480,516),fill=(30,230,35))
        self.assertEqual(enemy_bars(image),0)
        draw.rectangle((400,600,470,605),fill=(230,25,25))
        self.assertEqual(enemy_bars(image),1)
        self.assertEqual(enemy_bars(scene('circle')),0)

    def test_expand_control_requires_distinct_icon_in_expected_area(self):
        image=scene();self.assertIsNone(control(image,PANEL,'expand'))
        image.paste(template('expand'),(45,825))
        self.assertIsNotNone(control(image,PANEL,'expand'))
        self.assertFalse(dungeon_visible(image))

    def test_hidden_list_never_causes_seek_or_skull_assumption(self):
        cfg=config();cfg['avoidance_mode']='Dodge'
        runner=Runner(Device([fixture('last-dead')]*5),cfg,FastControl())
        runner.panel_policy.hidden=True
        runner.ensure_combat_screen=Mock()
        runner.panel_policy.update=Mock(side_effect=['expand',None])
        def toggle(image,kind):
            self.assertEqual(kind,'expand');runner.panel_policy.hidden=False;return True
        runner.toggle_boss_panel=Mock(side_effect=toggle)
        runner.visible=Mock(return_value={7:object()})
        runner.row_status=Mock(return_value=('skull',None))
        runner.seek=Mock();runner.observe_warning=Mock()
        with patch('legion.engine.enemy_bars',return_value=0):runner.wait_with_avoidance(7)
        self.assertEqual(runner.visible.call_count,2)
        runner.toggle_boss_panel.assert_called_once()
        runner.seek.assert_not_called();runner.observe_warning.assert_not_called()

    def test_toggle_rejects_old_frames_and_respects_stop(self):
        cfg=config();runner=Runner(Device([scene()]),cfg,FastControl())
        runner.tap=Mock();runner.capture_started=time.monotonic()-2
        with patch('legion.engine.dungeon_visible',return_value=True),patch('legion.engine.panel_control',return_value=Mock(x=340,y=760)):
            self.assertFalse(runner.toggle_boss_panel(scene(),'collapse'))
            runner.control.stop.set()
            with self.assertRaises(Stopped):runner.toggle_boss_panel(scene(),'collapse')
        runner.tap.assert_not_called()
