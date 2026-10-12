import unittest
from unittest.mock import Mock,patch
import time
import numpy as np
from PIL import Image, ImageDraw
from pathlib import Path
from legion.combat_panel import PanelPolicy, boss_bar, control, dungeon_visible, template
from legion.avoidance import world_mask
from legion.navigation import registration_mask
from legion.engine import Runner,Stopped,RunError
from test_runner import config,Device,FastControl,fixture
from test_avoidance import scene,PANEL


class StaleRetreatInspectionTests(unittest.TestCase):
    def test_live_stall_frame_has_no_boss_hud_and_exposes_goal_control(self):
        image=Image.open(Path(__file__).parent/'fixtures/snakebog-post-liora-stall.png')
        self.assertTrue(dungeon_visible(image));self.assertFalse(boss_bar(image))
        self.assertIsNotNone(control(image,PANEL,'expand'))

    def test_quiet_inspection_respects_warning_motion_video_and_boss_return(self):
        policy=PanelPolicy();policy.update(True,0,boss=True);policy.changed(True,0)
        policy.update(False,.5,boss=False)
        for now in np.arange(.5,6.5,.5):
            self.assertFalse(policy.stale_retreat_inspection(now,False,True))
        self.assertTrue(policy.stale_retreat_inspection(6.5,False,True))
        self.assertFalse(policy.stale_retreat_inspection(7,True,True))
        for now in (7.5,8,8.5,9,9.5,10):self.assertFalse(policy.stale_retreat_inspection(now,False,True))
        self.assertTrue(policy.stale_retreat_inspection(10.5,False,True))
        self.assertFalse(policy.stale_retreat_inspection(11,False,False))
        self.assertFalse(policy.stale_retreat_inspection(20,False,True))
        policy.dodge_input(20)
        self.assertFalse(policy.stale_retreat_inspection(21,False,True))
        policy.update(True,22,boss=True)
        self.assertFalse(policy.stale_retreat_inspection(22,False,True))
        policy.begin_encounter()
        self.assertIsNone(policy.inspection_quiet_since)

    def test_stale_retreat_opens_list_and_requires_two_skulls_to_finish(self):
        from types import SimpleNamespace
        image=Image.open(Path(__file__).parent/'fixtures/snakebog-post-liora-stall.png')
        cfg=config();cfg['avoidance_mode']='Dodge'
        runner=Runner(Device([image]),cfg,FastControl())
        now=[10.];runner.control.active_time=lambda:now[0]
        runner.panel_policy.update(True,9,boss=True);runner.panel_policy.changed(True,9)
        def screen():
            now[0]+=.5
            self.assertLess(now[0],20,'Old retreat still blocks skull inspection')
            # Scanner analysis produces useful UI frames at 0.3-0.6s age.
            # Alternating around the movement deadline must not perpetually
            # reset this separate, non-movement skull inspection.
            runner.capture_started=now[0]-(.55 if int(now[0]*2)%2 else .3);return image
        runner.screen=screen;runner.ensure_combat_screen=Mock()
        runner.observe_warning=Mock(return_value=SimpleNamespace(state='blocked'))
        runner.visible=Mock(return_value={1:object()});runner.row_status=Mock(return_value=('skull',None))
        runner.seek=Mock();runner.wait_combat_frame=Mock()
        def toggle(im,kind,**kw):
            self.assertEqual(kind,'expand');self.assertGreaterEqual(now[0],16.5)
            runner.panel_policy.changed(False,now[0]);return True
        runner.toggle_boss_panel=Mock(side_effect=toggle)
        with patch('legion.engine.time.monotonic',side_effect=lambda:now[0]):runner.wait_with_avoidance(1)
        runner.toggle_boss_panel.assert_called_once();self.assertEqual(runner.row_status.call_count,2)
        runner.seek.assert_not_called();self.assertFalse(runner.adb.taps or runner.adb.swipes)

    def test_living_battlefield_enemy_still_blocks_stale_retreat_inspection(self):
        from types import SimpleNamespace
        for state in ('blocked','clear'):
            runner=Runner(Device([scene()]),config(),FastControl());runner.avoidance_mode='Dodge'
            runner.positioning=SimpleNamespace(phase='escape')
            runner.panel_policy.hidden=True;runner.panel_policy.boss_seen=True
            runner.ensure_combat_screen=Mock();runner.observe_warning=Mock(return_value=SimpleNamespace(state=state))
            runner.panel_policy.update=Mock(return_value='expand')
            runner.panel_policy.stale_retreat_inspection=Mock(return_value=True)
            runner.toggle_boss_panel=Mock();runner.wait_combat_frame=Mock(side_effect=Stopped)
            with patch('legion.engine.boss_bar',return_value=False),patch('legion.preclear.enemy_bars',return_value=1):
                with self.assertRaises(Stopped):runner.wait_with_avoidance(1)
            runner.toggle_boss_panel.assert_not_called()

    def test_expired_retreat_and_recorded_pet_bar_allow_fresh_skull_inspection(self):
        from types import SimpleNamespace
        from legion.positions import PositionController
        from legion.preclear import enemy_bars
        image=Image.open(Path(__file__).parent/'fixtures/moonclaw-post-garr-pet-stall.png')
        self.assertFalse(boss_bar(image));self.assertEqual(enemy_bars(image,None),1)
        self.assertIsNotNone(control(image,PANEL,'expand'))
        runner=Runner(Device([image]),config(),FastControl());runner.avoidance_mode='Dodge'
        now=[10.];runner.control.active_time=lambda:now[0]
        runner.positioning=PositionController(None,None)
        runner.positioning.phase='escape';runner.positioning.phase_at=0.;runner.positioning.warning_at=0.
        runner.panel_policy.update(True,9,boss=True);runner.panel_policy.changed(True,9)
        def screen():
            now[0]+=.5
            self.assertLess(now[0],20,'Expired retreat and pet bar blocked the skull check')
            runner.capture_started=now[0]-.55
            return image
        runner.screen=screen;runner.ensure_combat_screen=Mock()
        runner.observe_warning=Mock(return_value=SimpleNamespace(state='clear'))
        runner.visible=Mock(return_value={3:object()});runner.row_status=Mock(return_value=('skull',None))
        runner.seek=Mock();runner.start_encounter=Mock();runner.wait_combat_frame=Mock()
        def toggle(im,kind,**kwargs):
            self.assertEqual(kind,'expand');self.assertGreaterEqual(now[0],12.)
            runner.panel_policy.changed(False,now[0]);return True
        runner.toggle_boss_panel=Mock(side_effect=toggle)
        with patch('legion.engine.time.monotonic',side_effect=lambda:now[0]):
            runner.wait_with_avoidance(3)
        runner.toggle_boss_panel.assert_called_once()
        self.assertEqual(runner.row_status.call_count,2)
        runner.seek.assert_not_called();runner.start_encounter.assert_not_called()
        self.assertFalse(runner.adb.taps or runner.adb.swipes)


class CombatPanelTests(unittest.TestCase):
    def test_failed_go_is_retried_for_same_boss_but_never_during_warning_or_enemy(self):
        from types import SimpleNamespace
        for state,enemies,expected in [('clear',0,True),('candidate',0,False),('clear',1,False)]:
            runner=Runner(Device([scene()]),config(),FastControl())
            runner.cfg['max_wait']=100
            now=[0]
            def screen():
                now[0]+=1
                if now[0]>25:raise Stopped()
                return scene()
            runner.screen=screen;runner.control.active_time=lambda:now[0]
            runner.ensure_combat_screen=Mock();runner.observe_warning=Mock(return_value=SimpleNamespace(state=state))
            runner.visible=Mock(return_value={3:object()});runner.row_status=Mock(return_value=('go',None))
            runner.panel_policy.update=Mock(return_value=None)
            runner.start_encounter=Mock(side_effect=Stopped)
            runner.wait_combat_frame=Mock()
            with patch('legion.engine.boss_bar',return_value=False),patch('legion.preclear.enemy_bars',return_value=enemies):
                with self.assertRaises(Stopped):runner.wait_with_avoidance(3)
            if expected:runner.start_encounter.assert_called_once_with(3)
            else:runner.start_encounter.assert_not_called()

    def test_lava_background_and_dark_bar_interior_still_identify_boss(self):
        im=Image.new('RGB',(780,1387),(165,155,140))
        im.paste(Image.open(Path(__file__).parent/'fixtures/kaelthar-lava-hud.png'),(0,90))
        self.assertTrue(boss_bar(im))
        for box in ((20,103,120,159),(503,146,543,191),(265,156,325,186),(115,176,505,190)):
            obscured=im.copy();ImageDraw.Draw(obscured).rectangle(box,fill=(165,155,140))
            self.assertFalse(boss_bar(obscured),box)

    def test_stale_red_objects_cannot_keep_list_hidden_after_boss_bar_disappears(self):
        policy=PanelPolicy()
        policy.update(4,10,boss=True)
        self.assertEqual(policy.update(4,10.1,boss=True),'collapse')
        policy.changed(True,10.1)
        for t in (11,11.7,12.4):self.assertIsNone(policy.update(4,t,boss=False))
        self.assertEqual(policy.update(4,12.5,boss=False),'expand')
        policy.changed(False,12.5)
        self.assertTrue(policy.boss_seen)
        for t in (12.6,13,15,30):self.assertIsNone(policy.update(4,t,boss=False))
        policy.begin_encounter()
        self.assertFalse(policy.boss_seen)
        self.assertIsNone(policy.update(4,31,boss=False))
        self.assertEqual(policy.update(4,31.1,boss=False),'collapse')

    def test_boss_bar_return_resets_absence_and_blocks_panel_reopening(self):
        policy=PanelPolicy();policy.update(1,10,boss=True);policy.changed(True,10)
        self.assertIsNone(policy.update(4,11,boss=False))
        self.assertIsNone(policy.update(4,12.4,boss=True))
        self.assertIsNone(policy.update(4,13,boss=False))
        self.assertIsNone(policy.update(4,14.4,boss=False))
        self.assertEqual(policy.update(4,14.5,boss=False),'expand')

    def test_unseen_boss_allows_bounded_inspection_despite_false_enemy_bars(self):
        policy=PanelPolicy();policy.changed(True,10)
        self.assertIsNone(policy.update(1,11,boss=False))
        self.assertIsNone(policy.update(1,16.9,boss=False))
        self.assertEqual(policy.update(1,17,boss=False),'expand')
        self.assertIsNone(policy.update(1,17.1,boss=True))

    def test_boss_memory_survives_temporary_inspection_and_rehide(self):
        policy=PanelPolicy();policy.update(1,10,boss=True);policy.changed(True,10)
        policy.update(4,11,boss=False)
        self.assertEqual(policy.update(4,12.5,boss=False),'expand')
        policy.changed(False,12.5)
        self.assertIsNone(policy.update(4,15,boss=False))
        policy.changed(True,16)  # The game or user collapses it again.
        self.assertEqual(policy.update(4,16.1,boss=False),'expand')

    def test_real_boss_return_allows_rehide_without_erasing_encounter_memory(self):
        policy=PanelPolicy();policy.update(1,10,boss=True);policy.changed(True,10)
        policy.update(1,11,boss=False);policy.changed(False,13)
        self.assertIsNone(policy.update(1,15,boss=True))
        self.assertEqual(policy.update(1,15.1,boss=True),'collapse')
        policy.changed(True,15.1)
        for t in (20,40,80):self.assertIsNone(policy.update(1,t,boss=True))

    def test_combat_guard_checks_expected_control_and_rechecks_changed_state(self):
        runner=Runner(Device([scene()]),config(),FastControl())
        runner.ensure_dungeon_screen=Mock()
        image=scene()
        with patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.panel_control',return_value=object()) as locate:
            runner.ensure_combat_screen(image)
            self.assertEqual([call.args[2] for call in locate.call_args_list],['collapse'])
            runner.ensure_dungeon_screen.assert_not_called()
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

    def test_boss_hud_requires_frame_percentage_and_bar_outline(self):
        image=scene();draw=ImageDraw.Draw(image)
        draw.rectangle((110,171,360,187),fill=(205,30,40))
        self.assertFalse(boss_bar(image))  # Red rectangle alone is not health.
        image.paste(template('boss-frame'),(50,112))
        self.assertFalse(boss_bar(image))
        image.paste(template('boss-percent'),(293,162))
        self.assertFalse(boss_bar(image))
        draw.rectangle((110,158,520,160),fill=(0,0,0))
        draw.rectangle((110,183,520,186),fill=(0,0,0))
        self.assertTrue(boss_bar(image))
        # Almost-empty / zero red fill still counts as a visible health HUD.
        draw.rectangle((110,162,260,182),fill=(45,45,45))
        draw.rectangle((330,162,520,182),fill=(45,45,45))
        self.assertTrue(boss_bar(image))
        draw.rectangle((50,112,110,137),fill=(45,45,45))
        self.assertFalse(boss_bar(image))

    def test_recorded_hud_for_each_snakebog_boss_and_low_health(self):
        cases=Image.open(Path(__file__).parent/'fixtures'/'boss-hud-cases.png')
        self.assertEqual(cases.height,8*90)
        for i in range(8):
            image=Image.new('RGB',(780,1377),(100,100,100))
            image.paste(cases.crop((0,i*90,780,(i+1)*90)),(0,104))
            with self.subTest(boss=i+1):
                self.assertTrue(boss_bar(image))
                self.assertTrue(boss_bar(image.convert('RGBA')))
                self.assertTrue(boss_bar(image.resize((1560,2754))))

    def test_ed_van_crest_on_gold_deck_and_actual_hud_disappearance(self):
        cases=Image.open(Path(__file__).parent/'fixtures'/'ed-van-hud-cases.png')
        for i,expected in enumerate((True,False,False,False)):
            image=Image.new('RGB',(780,1385),(100,100,100))
            image.paste(cases.crop((0,i*120,780,(i+1)*120)),(0,90))
            with self.subTest(frame=i):self.assertEqual(boss_bar(image),expected)
        # Engraved crest alone must not promote scenery to a boss health bar.
        image.paste(cases.crop((0,0,780,120)),(0,90))
        ImageDraw.Draw(image).rectangle((265,159,325,189),fill=(100,100,100))
        self.assertFalse(boss_bar(image))

    def test_dodge_grace_renews_after_every_sent_input(self):
        policy=PanelPolicy();policy.update(True,0,boss=True);policy.changed(True,0)
        policy.dodge_input(1)
        self.assertIsNone(policy.update(False,1.1,boss=False))
        self.assertIsNone(policy.update(False,3.9,boss=False))
        policy.dodge_input(3.9)
        self.assertIsNone(policy.update(False,6.8,boss=False))
        self.assertEqual(policy.update(False,6.91,boss=False),'expand')
        self.assertEqual(policy.diagnostic(6.91)['dodge_grace_seconds'],0)

    def test_oct8_ed_van_bar_uses_arrow_when_deck_obscures_crest(self):
        cases=Image.open(Path(__file__).parent/'fixtures'/'ed-van-oct8-hud.png')
        for i,expected in enumerate((True,True,True,True,False,False)):
            image=Image.new('RGB',(780,1387),(100,100,100))
            image.paste(cases.crop((0,i*120,780,(i+1)*120)),(0,90))
            with self.subTest(frame=i):self.assertEqual(boss_bar(image),expected)
        image.paste(cases.crop((0,0,780,120)),(0,90))
        no_arrow=image.copy();ImageDraw.Draw(no_arrow).rectangle((503,145,543,192),fill=(210,170,80))
        self.assertFalse(boss_bar(no_arrow))
        no_percent=image.copy();ImageDraw.Draw(no_percent).rectangle((265,156,325,187),fill=(210,170,80))
        self.assertFalse(boss_bar(no_percent))

    def test_boss_return_during_dodge_grace_prevents_reopen(self):
        policy=PanelPolicy();policy.update(True,0,boss=True);policy.changed(True,0)
        policy.dodge_input(1)
        policy.update(False,2,boss=False)
        policy.update(True,3.9,boss=True)
        self.assertIsNone(policy.update(True,4.1,boss=True))
        self.assertIsNone(policy.update(False,4.2,boss=False))
        self.assertEqual(policy.update(False,5.71,boss=False),'expand')

    def test_hidden_panel_exposes_floor_but_keeps_auto_and_minimap_excluded(self):
        for mask in (world_mask,registration_mask):
            before=mask((780,1387),PANEL);after=mask((780,1387),None)
            self.assertFalse(before[900,250]);self.assertTrue(after[900,250])
            self.assertFalse(after[900,680]);self.assertFalse(after[400,690])

    def test_battlefield_bars_and_warning_fill_are_not_boss_hud(self):
        image=scene('small-ring');draw=ImageDraw.Draw(image)
        draw.rectangle((400,510,480,516),fill=(30,230,35))
        draw.rectangle((400,600,470,605),fill=(230,25,25))
        self.assertFalse(boss_bar(image))
        self.assertFalse(boss_bar(scene('circle')))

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
        def toggle(image,kind,**kwargs):
            self.assertEqual(kind,'expand');runner.panel_policy.hidden=False;return True
        runner.toggle_boss_panel=Mock(side_effect=toggle)
        runner.visible=Mock(return_value={7:object()})
        runner.row_status=Mock(return_value=('skull',None))
        runner.seek=Mock();runner.observe_warning=Mock()
        with patch('legion.engine.boss_bar',return_value=False):runner.wait_with_avoidance(7)
        self.assertEqual(runner.visible.call_count,2)
        runner.toggle_boss_panel.assert_called_once()
        runner.seek.assert_not_called();self.assertEqual(runner.observe_warning.call_count,3)

    def test_manual_combat_uses_framed_enemy_bars_without_large_boss_hud(self):
        p=PanelPolicy()
        self.assertIsNone(p.update(1,0,boss=False,framed_enemies=True))
        self.assertEqual(p.update(1,.1,boss=False,framed_enemies=True),'collapse')
        p.changed(True,.1)
        for t in (1,8,20,40):self.assertIsNone(p.update(1,t,boss=False,framed_enemies=True))
        self.assertEqual(p.update(0,42,boss=False,framed_enemies=True),'expand')

    def test_movement_dispatch_precedes_slow_list_matching(self):
        from types import SimpleNamespace
        cfg=config();cfg['avoidance_mode']='Dodge'
        runner=Runner(Device([scene()]),cfg,FastControl())
        runner.ensure_combat_screen=Mock()
        order=[]
        runner.observe_warning=lambda image:order.append('movement') or SimpleNamespace(state='clear')
        def visible(*args,**kwargs):
            order.append('list');raise Stopped()
        runner.visible=visible
        with self.assertRaises(Stopped):runner.wait_with_avoidance(0)
        self.assertEqual(order,['movement','list'])

    def test_warning_is_evaluated_before_panel_and_prevents_toggle(self):
        from types import SimpleNamespace
        for state in ('checking','candidate','blocked','holding'):
            cfg=config();cfg['avoidance_mode']='Dodge'
            runner=Runner(Device([scene()]),cfg,FastControl())
            runner.panel_policy.hidden=True
            runner.ensure_combat_screen=Mock()
            runner.panel_policy.update=Mock(return_value='expand')
            runner.toggle_boss_panel=Mock()
            runner.seek=Mock()
            def observe(image):
                runner.panel_policy.update.assert_not_called()
                runner.control.stop.set()
                return SimpleNamespace(state=state)
            runner.observe_warning=observe
            with self.assertRaises(Stopped):runner.wait_with_avoidance(0)
            runner.toggle_boss_panel.assert_not_called()
            runner.seek.assert_not_called()

    def test_combat_toggle_does_not_block_scanning_for_a_screenshot_or_retap(self):
        runner=Runner(Device([scene()]),config(),FastControl())
        runner.capture_started=time.monotonic();runner.native_size=(780,1387)
        runner.screen=Mock(side_effect=AssertionError('Blocking screenshot'))
        with patch('legion.engine.dungeon_visible',return_value=True),patch('legion.engine.panel_control',return_value=Mock(x=340,y=760)):
            self.assertTrue(runner.toggle_boss_panel(scene(),'expand',deferred=True))
            self.assertFalse(runner.toggle_boss_panel(scene(),'expand',deferred=True))
        self.assertEqual(len(runner.adb.taps),1)
        self.assertFalse(runner.control.waits)
        runner.screen.assert_not_called()

    def test_missing_boss_row_cannot_start_scrolling_during_warning(self):
        from types import SimpleNamespace
        for state in ('checking','candidate','blocked','holding'):
            runner=Runner(Device([scene()]),config(),FastControl())
            runner.ensure_combat_screen=Mock();runner.visible=Mock(return_value={})
            runner.panel_policy.update=Mock(return_value=None)
            runner.seek=Mock();calls=[]
            def observe(image):
                calls.append(state)
                if len(calls)==4:runner.control.stop.set()
                return SimpleNamespace(state=state)
            runner.observe_warning=observe
            with self.assertRaises(Stopped):runner.wait_with_avoidance(0)
            self.assertEqual(len(calls),4)
            runner.seek.assert_not_called()

    def test_toggle_rejects_old_frames_and_respects_stop(self):
        cfg=config();runner=Runner(Device([scene()]),cfg,FastControl())
        runner.tap=Mock();runner.capture_started=time.monotonic()-2
        with patch('legion.engine.dungeon_visible',return_value=True),patch('legion.engine.panel_control',return_value=Mock(x=340,y=760)):
            self.assertFalse(runner.toggle_boss_panel(scene(),'collapse'))
            runner.control.stop.set()
            with self.assertRaises(Stopped):runner.toggle_boss_panel(scene(),'collapse')
        runner.tap.assert_not_called()
