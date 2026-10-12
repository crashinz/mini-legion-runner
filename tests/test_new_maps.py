import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,Mock
import cv2
import numpy as np
from PIL import Image,ImageDraw
from legion.config import assets,load,save
from legion.navigation import MapNavigator,MapView,navigator_for_config,map_family
from legion.leader import read_coordinates,LeaderPosition
from legion.avoidance import warm_floor_warning,DodgePlan
from legion.positions import PositionController,boss_positions,grid_route,waypoint
from legion.joystick import escape_gesture
from legion.warning_scan import SceneryReferences
from legion.preclear import MobClearance,enemy_bars,mob_target_bar,encounter_point,staging_point,landmarks,near_staging
from test_joystick import scene


class NewMapTests(unittest.TestCase):
    def test_compact_mob_target_blocks_clearance_when_low_hp_bars_disappear(self):
        state=MobClearance([2000,1000]);state.travel_to([1000,1000]);state.input_stopped(0)
        for t in (37,39,41):
            image=Image.open(Path(__file__).parent/f'fixtures/sareal-mobs-{t}.png')
            self.assertEqual(enemy_bars(image,None),0)
            self.assertTrue(mob_target_bar(image))
            self.assertEqual(state.update([1000,1000],t,mob_target_bar(image)),'fight')
            self.assertIsNone(state.clear_since)
        for name in ('marned-pet-stop','maltag-pet-stop','rageabyss-mob-stop','sareal-solo-warning'):
            self.assertFalse(mob_target_bar(Image.open(Path(__file__).parent/f'fixtures/{name}.png')),name)

    def test_missing_observations_do_not_count_as_quiet_combat(self):
        state=MobClearance([2000,1000]);state.travel_to([1000,1000]);state.input_stopped(0)
        for t in (4,5,10,11,12,13,14):
            self.assertEqual(state.update([1000,1000],t,0),'settle')
        self.assertEqual(state.update([1000,1000],15,0),'cleared')

    def test_solo_warning_does_not_create_followers_from_green_names(self):
        from legion.avoidance import party_positions,world_mask
        image=Image.open(Path(__file__).parent/'fixtures/sareal-solo-warning.png')
        points=party_positions(image,world_mask(image.size,None),(390,735))
        self.assertEqual(len(points),1)
        self.assertLess(np.linalg.norm(np.array(points[0])-[390,735]),15)

    def test_optional_stop_skips_missing_routes_instead_of_retrying_forever(self):
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(scene()))
        for saved in (True,False):
            with self.subTest(saved_stop=saved):
                cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}} if saved else {})
                device=Device([scene()]);logs=[]
                runner=Runner(device,cfg,FastControl(),lambda k,v:logs.append(v) if k=='log' else None)
                runner.panel_policy.hidden=True;runner.ensure_combat_screen=lambda im:None
                nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
                with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False), \
                     patch('legion.leader.LeaderPosition.locate',return_value=(390,500)), \
                     patch('legion.preclear.staging_point',return_value=np.array([390,750])), \
                     patch('legion.positions.grid_route',return_value=None):
                    self.assertFalse(runner.clear_approach(0))
                self.assertTrue(any('Mob clearance unverified' in s for s in logs))
                self.assertFalse(device.taps or device.swipes)

    def test_optional_stop_movement_that_does_not_move_character_is_bounded(self):
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=1;return self.elapsed
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=Device([scene()]);logs=[];control=Clock()
        runner=Runner(device,cfg,control,lambda k,v:logs.append(v) if k=='log' else None)
        runner.panel_policy.hidden=True;runner.ensure_combat_screen=lambda im:None
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(scene()))
        nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False), \
             patch('legion.leader.LeaderPosition.locate',return_value=(390,500)), \
             patch('legion.preclear.enemy_bars',return_value=0),patch('legion.preclear.near_staging',return_value=True):
            self.assertFalse(runner.clear_approach(0))
        self.assertGreater(len(device.swipes),0);self.assertLess(control.elapsed,25)
        self.assertTrue(any('no position progress' in s for s in logs))
        self.assertFalse(any('saw no framed enemy' in s for s in logs))

    def test_manual_rage_bars_detect_enemies_and_exclude_remaining_pet_after_defeat(self):
        from legion.combat_panel import boss_bar
        panel=(.01282,.56957,.46154,.72098)
        for timestamp,minimum in ((755,1),(817,1),(770,0)):
            im=Image.open(Path(__file__).parent/f'fixtures/rage-manual-{timestamp}.png')
            self.assertFalse(boss_bar(im))
            count=enemy_bars(im,panel)
            if minimum:self.assertGreaterEqual(count,minimum)
            else:self.assertEqual(count,0)

    def test_staging_keeps_one_contact_through_arrival_and_gather_then_releases(self):
        import threading,time
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=.5;return self.elapsed
        capture=SimpleNamespace(joystick=True,stopped=threading.Event(),status=None,
            joystick_touch=Mock(),latest=lambda **kw:(scene(),time.monotonic()),close=Mock())
        class VideoDevice(Device):
            def start_capture(self,size):return capture
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=VideoDevice([scene()]);runner=Runner(device,cfg,Clock());runner.panel_policy.hidden=True
        runner.ensure_combat_screen=lambda im:None
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(scene()))
        nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        points=iter([(390,500),(390,570),(390,640),(390,750)])
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',side_effect=lambda *a:next(points,(390,750))),\
             patch('legion.preclear.enemy_bars',return_value=0),patch('legion.preclear.near_staging',return_value=True):
            self.assertTrue(runner.clear_approach(0))
        actions=[c.args[0] for c in capture.joystick_touch.call_args_list]
        self.assertEqual(actions[0],0);self.assertEqual(actions[-1],1)
        self.assertEqual(actions.count(0),1);self.assertGreaterEqual(actions.count(2),3)
        # Arrival centres the existing floating base; it does not release,
        # re-detect another centre, or keep steering past the reached stop.
        contact=capture.joystick_touch.call_args_list[0].args[1:]
        centered=[i for i,c in enumerate(capture.joystick_touch.call_args_list)
                  if c.args[0]==2 and c.args[1:]==contact]
        self.assertGreaterEqual(len(centered),2)
        for call in capture.joystick_touch.call_args_list[centered[0]:-1]:
            self.assertEqual(call.args,(2,*contact))
        self.assertFalse(device.swipes or device.taps);self.assertIsNone(runner.held_joystick)

    def test_three_maps_and_hero_variants_select_distinct_assets(self):
        for family,expected in [('f1001',(7500,4000)),('f1002',None),('f1003',(12237,5788))]:
            for key in (family,'S_'+family):
                nav=navigator_for_config(dict(catalog_id=key,avoidance_mode='Dodge'))
                self.assertEqual(map_family(key),family)
                if expected:self.assertEqual(tuple(nav.world_size),expected)
                self.assertGreater(nav.grid.sum(),1000)
                self.assertIsNone(navigator_for_config(dict(catalog_id=key,avoidance_mode='Off')))

    def test_optional_stop_rejected_input_is_bounded_and_never_claims_clearance(self):
        import threading,time
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=1;return self.elapsed
        capture=SimpleNamespace(joystick=True,stopped=threading.Event(),status=None,
            joystick_touch=Mock(),latest=lambda **kw:(scene(),time.monotonic()),close=Mock())
        class VideoDevice(Device):
            def start_capture(self,size):return capture
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=VideoDevice([scene()]);logs=[];runner=Runner(device,cfg,Clock(),lambda k,v:logs.append(v) if k=='log' else None)
        runner.panel_policy.hidden=True;runner.ensure_combat_screen=lambda im:None
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(scene()))
        nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',return_value=(390,750)),\
             patch('legion.held_joystick.HeldJoystick.steer',return_value=False):
            self.assertFalse(runner.clear_approach(0))
        self.assertTrue(any('Mob clearance unverified' in s for s in logs))
        capture.joystick_touch.assert_not_called();self.assertFalse(device.taps or device.swipes)

    def test_dim_scenery_matches_independent_user_coordinate_and_rejects_wrong_map(self):
        im=Image.open(Path(__file__).parent/'fixtures/dim-mine-clearing.png')
        nav=MapNavigator(assets()/'navigation/dim-mine.npz');view=nav.locate(im,None)
        self.assertIsNotNone(view)
        position=(view.screen_to_map@np.array([390,735,1]))/60
        self.assertLess(np.linalg.norm(position-[156.5,28.5]),1)
        self.assertIsNone(MapNavigator(assets()/'navigation/rageabyss.npz').locate(im,None))
        self.assertIsNone(nav.locate(Image.new('RGB',im.size),None))

    def test_rage_scenery_matches_recorded_minimap(self):
        im=Image.open(Path(__file__).parent/'fixtures/rageabyss-scenery.png')
        nav=MapNavigator(assets()/'navigation/rageabyss.npz');view=nav.locate(im,None)
        self.assertIsNotNone(view)
        position=(view.screen_to_map@np.array([390,im.height*.53,1]))/60
        self.assertLess(np.linalg.norm(position-[88.5,25.5]),1)

    def test_all_observed_landmarks_have_nearby_terrain_and_dim_stops_are_reachable(self):
        for family,rows in landmarks().items():
            nav=navigator_for_config(dict(catalog_id=family,avoidance_mode='Preview'))
            for point in rows:self.assertIsNotNone(staging_point(nav,point),(family,point))
        nav=MapNavigator(assets()/'navigation/dim-mine.npz')
        self.assertFalse(nav.grid[22,102])
        point=staging_point(nav,[102,22]);self.assertLessEqual(np.linalg.norm(point-[6150,1350]),85)
        self.assertIsNotNone(grid_route(nav,[9390,1710],[9030,1830]))
        self.assertIsNone(staging_point(nav,[-100,-100]))

    def test_migrations_preserve_edits_skips_and_normal_hero_positions(self):
        with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,MINILEGION_DATA=folder):
            cfg=load();self.assertFalse(cfg['clear_mobs'])
            self.assertEqual(cfg['mob_stops']['f1003']['2'],[102,22])
            self.assertIsNone(cfg['mob_stops']['f1003']['5'])
            cfg['catalog_id']='S_f1003';self.assertEqual(boss_positions(cfg,3)['fight'],[9390,1710])
            cfg['mob_stops']['f1003']['0']=None;cfg['boss_positions']['f1003']['3']['enabled']=False
            save(cfg);again=load()
            self.assertIsNone(again['mob_stops']['f1003']['0']);self.assertIsNone(boss_positions(again,3))
            self.assertTrue(np.array_equal(encounter_point(again,0),np.array([60,53])*60+30))

    def test_warm_floor_overlay_not_normal_shadow_gold_or_grey(self):
        normal=np.array([[[233,163,30]]],np.int16)
        self.assertTrue(warm_floor_warning(np.array([[[229,66,26]]]),normal)[0,0])
        for current in [[[233,163,30]],[[150,70,20]],[[250,210,40]]]:
            self.assertFalse(warm_floor_warning(np.array([current]),normal)[0,0])
        self.assertFalse(warm_floor_warning(np.array([[[185,110,98]]]),np.array([[[170,160,140]]]))[0,0])


class LeaderTests(unittest.TestCase):
    def test_recorded_bridge_position_and_follower_feet(self):
        from legion.avoidance import party_positions,world_mask
        image=Image.open(Path(__file__).parent/'fixtures/snake-vexis-bridge.png')
        nav=navigator_for_config({'catalog_id':'f1002','avoidance_mode':'Dodge'})
        view=nav.locate(image,None);self.assertIsNotNone(view)
        leader=LeaderPosition();leader.locate(image,view,0)
        point=leader.locate(image,view,.1);self.assertIsNotNone(point)
        self.assertLess(np.linalg.norm(np.array(point)-(395,735)),40)
        party=party_positions(image,world_mask(image.size,None),point)
        self.assertEqual(len(party),2)
        self.assertTrue(any(np.linalg.norm(np.array(p)-(485,650))<35 for p in party))

    def test_snake_stop_defaults_preserve_saved_choices(self):
        for overrides in ({},{'5':[99,22],'6':[103,38]}):
            with tempfile.TemporaryDirectory() as folder,patch.dict(os.environ,{'MINILEGION_DATA':folder}):
                save({'catalog_id':'S_f1002','mob_stops':{'f1002':overrides}})
                cfg=load();rows=cfg['mob_stops']['f1002']
                self.assertEqual(rows['5'],overrides.get('5',[97,26]))
                self.assertEqual(rows['6'],overrides.get('6'))
                rows['5']=None;save(cfg)
                self.assertIsNone(load()['mob_stops']['f1002']['5'])

    def test_thin_commas_and_parenthesis_specks_do_not_hide_recorded_coordinates(self):
        for label,expected in [('96-11-thin',(96,11)),('100-15-thin',(100,15)),('105-37-noisy',(105,37))]:
            image=self.image(label)
            self.assertEqual(read_coordinates(image),expected)
            # Remove the actual numeric separator. A nearby small white
            # fragment must not stand in for it or concatenate the digits.
            rgb=np.asarray(image).copy()
            x=661 if expected!=(100,15) else 665
            rgb[300:305,x:x+4]=0
            self.assertIsNone(read_coordinates(Image.fromarray(rgb)))

    def image(self,label):
        im=Image.new('RGB',(780,1387));im.paste(Image.open(Path(__file__).parent/f'fixtures/minimap-{label}.png'),(580,280));return im

    def test_read_held_out_recorded_labels_and_no_label(self):
        for label,expected in [('201-34',(201,34)),('28-21',(28,21)),('156-28',(156,28)),('18-52',(18,52)),('18-58',(18,58))]:
            self.assertEqual(read_coordinates(self.image(label)),expected)
        self.assertIsNone(read_coordinates(Image.new('RGB',(780,1387))))

    def test_live_rage_stop_coordinate_survives_video_compression(self):
        for label in ('105-28-video','105-28-lossless'):
            image=self.image(label)
            self.assertEqual(read_coordinates(image),(105,28))
            # A covered digit must not reuse the preceding cached reading.
            ImageDraw.Draw(image).rectangle((636,280,646,313),fill='black')
            self.assertIsNone(read_coordinates(image))

    def test_repeated_label_cache_does_not_reuse_a_changed_or_covered_coordinate(self):
        image=self.image('18-52')
        for _ in range(3):self.assertEqual(read_coordinates(image),(18,52))
        image.paste(self.image('18-58'))
        self.assertEqual(read_coordinates(image),(18,58))
        image.paste((0,0,0),(580,280,725,313))
        self.assertIsNone(read_coordinates(image))

    def test_coordinate_label_requires_exactly_one_small_baseline_comma(self):
        image=self.image('18-52')
        from legion.leader import coordinate_parts
        parts=coordinate_parts(image)
        # Exercise the square comma that differs from the recorded templates.
        self.assertEqual(parts[3][1],1.)
        self.assertEqual(read_coordinates(image),(18,52))
        # Removing its pixels must not invent a separator between the digits.
        rgb=np.asarray(image).copy()
        crop=rgb[280:313,580:725]
        white=((crop.min(axis=2)>170)&(crop.max(axis=2)-crop.min(axis=2)<60)).astype(np.uint8)
        _,labels,stats,_=cv2.connectedComponentsWithStats(white)
        for i,(x,y,w,h,area) in enumerate(stats[1:],1):
            if w<=4 and h<=5:crop[labels==i]=0
        self.assertIsNone(read_coordinates(Image.fromarray(rgb)))

    def test_travel_position_survives_bounded_drag_but_rejects_stale_or_implausible_jump(self):
        image=Image.new('RGB',(780,1387));ground=np.full((1387,780),255,np.uint8)
        view=MapView(np.float64([[1,0,9000],[0,1,980]]),ground,30,0)
        for gap,cell,expected in [(.8,(157,28),True),(1.6,(157,28),False),(.8,(190,28),False)]:
            leader=LeaderPosition(max_gap=1.5)
            with patch('legion.leader.read_coordinates',return_value=(156,28)):
                leader.locate(image,view,0);self.assertIsNotNone(leader.locate(image,view,.1))
            with patch('legion.leader.read_coordinates',return_value=cell):
                self.assertEqual(leader.locate(image,view,.1+gap) is not None,expected)

    def test_coordinate_agreement_motion_outlier_and_terrain_guards(self):
        image=Image.new('RGB',(780,1387));ground=np.full((1387,780),255,np.uint8)
        view=MapView(np.float64([[1,0,9000],[0,1,980]]),ground,30,0)
        leader=LeaderPosition()
        with patch('legion.leader.read_coordinates',return_value=(156,28)):
            self.assertIsNone(leader.locate(image,view,0))
            self.assertEqual(leader.locate(image,view,.1),(390,730))
        with patch('legion.leader.read_coordinates',return_value=(157,28)):
            self.assertEqual(leader.locate(image,view,.2),(450,730))
        with patch('legion.leader.read_coordinates',return_value=(160,28)):
            self.assertIsNone(leader.locate(image,view,.3))
        with patch('legion.leader.read_coordinates',return_value=(156,28)):
            leader=LeaderPosition();leader.locate(image,view,1)
            ground[730,390]=0;self.assertIsNone(leader.locate(image,view,1.1))
            ground[730,390]=255;self.assertIsNone(leader.locate(image,view,2))

    def test_delayed_scanner_coordinates_cannot_rewind_leader_history(self):
        image=Image.new('RGB',(780,1387));ground=np.full((1387,780),255,np.uint8)
        view=MapView(np.float64([[1,0,9000],[0,1,980]]),ground,30,0)
        leader=LeaderPosition()
        with patch('legion.leader.read_coordinates',return_value=(156,28)):
            leader.locate(image,view,1);self.assertIsNotNone(leader.locate(image,view,1.1))
        with patch('legion.leader.read_coordinates',return_value=(190,28)) as reader:
            self.assertIsNone(leader.locate(image,view,1.05))
            self.assertIsNone(leader.locate(image,view,1.1))
            reader.assert_not_called()
        self.assertEqual(leader.confirmed,((156,28),1.1))
        with patch('legion.leader.read_coordinates',return_value=(157,28)):
            self.assertEqual(leader.locate(image,view,1.2),(450,730))


class ReferenceBankTests(unittest.TestCase):
    def test_failed_new_reference_can_fall_back_but_never_reuse_expired_pose(self):
        old=Mock(captured=1.,origin_at=1.,points=np.zeros((30,1,2)),failure='expired')
        fresh=Mock(captured=1.5,origin_at=1.5,points=np.zeros((40,1,2)),failure='track-lost')
        old.following.return_value.usable.return_value=False
        view=object();old.align.return_value=view;fresh.align.return_value=None
        bank=SceneryReferences(fresh,old)
        self.assertIs(bank.align(scene(),1.6,None),view);fresh.align.assert_called_once()
        old.align.return_value=None
        self.assertIsNone(bank.align(scene(),4,None))
        newer=Mock(captured=4.,points=np.zeros((20,1,2)))
        self.assertEqual(SceneryReferences(newer,bank).references,[newer])


class GatherTests(unittest.TestCase):
    def setup_gather(self):
        im=scene();danger=np.zeros((1387,780),np.uint8);danger[600:850,200:500]=255
        ground=np.full_like(danger,255);ground[:,745:]=0
        view=MapView(np.float64([[1,0,0],[0,1,0]]),ground,30,0)
        plan=DodgePlan('candidate',danger,(720,735),(720,735),leader_verified=True)
        control=PositionController(None,object(),gather_enabled=True)
        control.phase='escape';control.warning_at=1.;control.last_escape_input=.8;control.last_escape_direction=np.array([1.,0.])
        return im,plan,view,control

    def test_edge_hold_works_before_viewport_boundary_and_is_short(self):
        im,p,v,c=self.setup_gather();g=c.gather(p,v,p.danger,1.1)
        self.assertEqual(g.purpose,'gather');gesture=escape_gesture(im,g)
        self.assertIsNotNone(gesture);self.assertEqual(gesture[-1],650)
        self.assertAlmostEqual(g.gather_until,2.3)
        self.assertGreater(gesture[2],gesture[0])
        self.assertIsNone(c.gather(p,v,p.danger,2.4))

    def test_gather_needs_verified_clear_leader_recent_input_wall_and_away_direction(self):
        for scenario in ('unverified','no-input','no-wall','toward','danger','off'):
            im,p,v,c=self.setup_gather()
            if scenario=='unverified':p.leader_verified=False
            if scenario=='no-input':c.last_escape_input=None
            if scenario=='no-wall':v.walkable[:]=255
            if scenario=='toward':c.last_escape_direction=np.array([-1.,0.])
            if scenario=='danger':p.danger[735,720]=255
            if scenario=='off':c.gather_enabled=False
            self.assertIsNone(c.gather(p,v,p.danger,1.1),scenario)
        im,p,v,c=self.setup_gather();g=c.gather(p,v,p.danger,1.1)
        g.gather_direction=(-1.,0.);g.mapped_ground[:,650:670]=0
        self.assertIsNone(escape_gesture(im,g))


class MobClearTests(unittest.TestCase):
    def test_unreadable_go_video_checks_lossless_coordinates_before_stopping(self):
        from legion.engine import Runner,Stopped
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=2;return self.elapsed
        image=scene();cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[30,12]}})
        runner=Runner(Device([image]),cfg,Clock());runner.panel_policy.hidden=True
        runner.ensure_combat_screen=Mock();runner.restore_boss_panel=Mock();runner.start_encounter=Mock(return_value=object())
        original=runner.screen;calls=[]
        def screen(*args,**kwargs):
            calls.append(1)
            if len(calls)>2:raise Stopped()
            return original(*args,**kwargs)
        runner.screen=screen
        runner.position_screen=Mock(return_value=image)
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(image))
        nav=Mock(grid=np.ones((70,80),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',return_value=(390,750)),\
             patch('legion.leader.read_coordinates',side_effect=[None,(10,12)]):
            with self.assertRaises(Stopped):runner.clear_approach(0)
        runner.position_screen.assert_called_once()
        runner.start_encounter.assert_called_once_with(0)
        self.assertFalse(runner.adb.swipes or runner.adb.taps)

    def test_slow_map_analysis_uses_registered_new_video_or_sends_no_directional_input(self):
        import threading,time
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=.5;return self.elapsed
        for registered in (True,False):
            image=scene()
            capture=SimpleNamespace(joystick=True,stopped=threading.Event(),status=None,
                joystick_touch=Mock(),latest=lambda **kw:(image,time.monotonic()-.05),close=Mock())
            class VideoDevice(Device):
                def start_capture(self,size):return capture
            cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
            runner=Runner(VideoDevice([image]),cfg,Clock());runner.panel_policy.hidden=True
            runner.ensure_combat_screen=Mock()
            runner.start_encounter=Mock(side_effect=AssertionError('Readable nearby stop must not send Go'))
            runner.position_screen=Mock(wraps=runner.position_screen)
            view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(image))
            nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]))
            def slow(*args):
                runner.capture_started=time.monotonic()-1.1
                return view
            nav.locate.side_effect=slow
            with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
                 patch('legion.leader.LeaderPosition.locate',side_effect=lambda *a:(390,750) if runner.position_screen.called else None),\
                 patch('legion.leader.read_coordinates',return_value=(6,12)),\
                 patch('legion.preclear.enemy_bars',return_value=0),\
                 patch('legion.steering.TravelScenery.locate',side_effect=lambda image,nav,*a:nav.locate(image,None)),\
                 patch('legion.steering.refresh_travel_view',return_value=view if registered else None) as refresh:
                self.assertEqual(runner.clear_approach(0),registered)
            self.assertTrue(refresh.called)
            self.assertGreater(refresh.call_args.args[4]-refresh.call_args.args[2],1)
            # One fresh centered contact may cancel prior/manual navigation
            # before position acquisition. Registration failure still cannot
            # authorize any direction, arrival, or a new arena Go.
            actions=capture.joystick_touch.call_args_list
            self.assertTrue(actions)
            origin=actions[0].args[1:]
            self.assertTrue(all(call.args[1:]==origin for call in actions))
            self.assertEqual(actions[-1].args[0],1)
            runner.start_encounter.assert_not_called()
            if registered:runner.position_screen.assert_called_once()
            self.assertFalse(runner.adb.swipes or runner.adb.taps)

    def test_go_handoff_approach_and_gather_share_contact_then_combat_releases(self):
        import threading,time
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=.25;return self.elapsed
        image=scene();events=[];ctrl=Clock()
        capture=SimpleNamespace(joystick=True,stopped=threading.Event(),status=None,
            joystick_touch=Mock(side_effect=lambda *a:events.append((ctrl.elapsed,a))),
            latest=lambda **kw:(image,time.monotonic()),close=Mock())
        class VideoDevice(Device):
            def start_capture(self,size):return capture
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=VideoDevice([image]);runner=Runner(device,cfg,ctrl);runner.panel_policy.hidden=True
        runner.ensure_combat_screen=Mock();runner.restore_boss_panel=Mock()
        runner.start_encounter=Mock(return_value=object())
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(image))
        nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        points=iter([(390,500),(390,570),(390,640),(390,750)])
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',side_effect=lambda *a:next(points,(390,750))),\
             patch('legion.preclear.enemy_bars',side_effect=lambda *a,**kw:2 if ctrl.elapsed<8 else 0),\
             patch('legion.preclear.near_staging',return_value=False),\
             patch('legion.leader.read_coordinates',return_value=(6,12)),\
             patch('legion.preclear.GoApproach.near',return_value=True),\
             patch('legion.joystick.joystick_center',side_effect=[(390,967)]) as center:
            self.assertTrue(runner.clear_approach(0))
        runner.start_encounter.assert_called_once_with(0);center.assert_called_once()
        actions=[args[0] for _,args in events]
        self.assertEqual(actions.count(0),1);self.assertEqual(actions.count(1),1)
        self.assertEqual(actions[-1],1)
        # Release happens while enemies remain, so held movement cannot stop
        # Auto from fighting them; no position correction restarts the touch.
        self.assertLess(events[-1][0],8)
        self.assertGreaterEqual(sum(args==(2,390.,967.) for _,args in events),3)
        self.assertFalse(device.swipes or device.taps)

    def test_arrival_gathers_once_then_combat_drift_does_not_restart_steering(self):
        state=MobClearance([2000,1000]);state.travel_to([1000,1000])
        self.assertEqual(state.update([1000,1000],1,3),'stop')
        state.input_stopped(1)
        self.assertTrue(state.gathering(2.9))
        self.assertEqual(state.update([1100,1000],2.9,3),'settle')
        self.assertFalse(state.gathering(3))
        for t in (3,8,12,25):
            self.assertEqual(state.update([1250,1000],t,2),'fight')
            self.assertIsNone(state.clear_since)
            self.assertEqual(state.stopped_at,1)
        # Once combat ends, recover the stop if needed, then still require
        # quiet enemy observations. Fighting never implies clearance.
        self.assertEqual(state.update([1250,1000],26,0),'return')
        self.assertEqual(state.update([1000,1000],27,0),'settle')
        for t in range(28,32):self.assertEqual(state.update([1000,1000],t,0),'settle')
        self.assertEqual(state.update([1000,1000],32,0),'cleared')

    def test_go_handoff_anticipates_motion_but_rejects_stale_or_implausible_readings(self):
        from legion.preclear import approaching_staging
        stop=np.array([1200,0])
        previous=(10,np.array([400,0]))
        self.assertTrue(approaching_staging([600,0],previous,10.5,stop))
        self.assertFalse(approaching_staging([600,0],previous,13,stop))
        self.assertFalse(approaching_staging([600,0],previous,10.1,stop))
        self.assertFalse(approaching_staging([300,0],previous,10.5,stop))

    def test_rageabyss_brown_ground_between_party_bars_is_not_an_enemy(self):
        image=Image.open(Path(__file__).parent/'fixtures/rageabyss-mob-stop.png')
        self.assertEqual(enemy_bars(image,None),0)
        state=MobClearance([6000,2200]);state.travel_to([5800,2200]);state.input_stopped(0)
        for t in range(5,11):phase=state.update([5800,2200],t,enemy_bars(image,None))
        self.assertEqual(phase,'cleared')
        # A real red bar in the same scene must still prevent clearance.
        enemy=image.copy();draw=ImageDraw.Draw(enemy)
        draw.rectangle((480,720,583,732),fill='black')
        draw.rectangle((483,723,580,728),fill=(210,25,30))
        self.assertEqual(enemy_bars(enemy,None),1)

    def test_recorded_pet_cannot_hold_mob_clearance_but_nearby_enemy_still_does(self):
        image=Image.open(Path(__file__).parent/'fixtures/marned-pet-stop.png')
        details={}
        self.assertEqual(enemy_bars(image,None,details),0)
        self.assertEqual(details,{'enemies':0,'friendly_pets':1})
        state=MobClearance([3000,1500]);state.travel_to([2850,1590]);state.input_stopped(0)
        for t in range(5,10):self.assertEqual(state.update([2850,1590],t,enemy_bars(image,None)),'settle')
        self.assertEqual(state.update([2850,1590],10,enemy_bars(image,None)),'cleared')
        enemy=image.copy();draw=ImageDraw.Draw(enemy)
        draw.rectangle((480,720,583,732),fill='black')
        draw.rectangle((483,723,580,728),fill=(210,25,30))
        self.assertEqual(enemy_bars(enemy,None),1)

    def test_pet_exclusion_requires_attached_badge_but_not_name(self):
        image=Image.open(Path(__file__).parent/'fixtures/marned-pet-stop.png')
        unclear=image.copy();ImageDraw.Draw(unclear).rectangle((340,704,373,760),fill=(100,100,100))
        self.assertEqual(enemy_bars(unclear,None),1)
        renamed=image.copy();ImageDraw.Draw(renamed).rectangle((350,650,485,690),fill=(100,100,100))
        self.assertEqual(enemy_bars(renamed,None),0)

    def test_maltag_pet_on_different_background_does_not_stall(self):
        image=Image.open(Path(__file__).parent/'fixtures/maltag-pet-stop.png')
        details={}
        self.assertEqual(enemy_bars(image,None,details),0)
        self.assertEqual(details,{'enemies':0,'friendly_pets':1})
        # A damaged pet has a shorter red fill, but the same left attachment.
        injured=image.copy();ImageDraw.Draw(injured).rectangle((449,489,508,494),fill='black')
        self.assertEqual(enemy_bars(injured,None),0)

    def test_pet_badge_ignores_surrounding_party_text_and_health_bars(self):
        for name in ('dim-mine-entry.png','dim-mine-clearing.png','dim-mine-party-route.png'):
            with self.subTest(scene=name):
                image=Image.open(Path(__file__).parent/'fixtures'/name)
                details={}
                self.assertEqual(enemy_bars(image,None,details),0)
                self.assertEqual(details['friendly_pets'],1)

    def test_nearby_pet_badge_does_not_hide_another_enemy(self):
        image=Image.open(Path(__file__).parent/'fixtures/maltag-pet-stop.png')
        for x,y in ((449,506),(460,466),(390,474),(480,550)):
            nearby=image.copy();draw=ImageDraw.Draw(nearby)
            draw.rectangle((x-2,y-3,x+93,y+9),fill='black')
            draw.rectangle((x,y,x+90,y+5),fill=(210,25,30))
            self.assertGreaterEqual(enemy_bars(nearby,None),1)

    def test_go_handles_far_travel_then_stationary_joystick_cancels_near_stop(self):
        import time
        from legion.engine import Runner,Stopped
        from test_runner import config,Device,FastControl
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[30,12]}})
        device=Device([scene()]);runner=Runner(device,cfg,FastControl());runner.panel_policy.hidden=True
        runner.ensure_combat_screen=lambda im:None;runner.restore_boss_panel=Mock()
        runner.start_encounter=Mock(return_value=object())
        original=runner.screen;calls=[]
        def screen():
            calls.append(1)
            if len(calls)>3:raise Stopped()
            self.assertEqual(len(device.swipes),0)
            return original()
        runner.screen=screen
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(scene()))
        nav=Mock(grid=np.ones((70,80),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',return_value=(390,750)),\
             patch('legion.leader.read_coordinates',side_effect=[(10,12),(29,12)]):
            with self.assertRaises(Stopped):runner.clear_approach(0)
        runner.start_encounter.assert_called_once_with(0)
        self.assertEqual(len(device.swipes),1)
        x1,y1,x2,y2,ms=device.swipes[0]
        self.assertEqual((x1,y1),(x2,y2));self.assertEqual(ms,625)
        self.assertEqual(nav.locate.call_count,1)  # Go needs no repeated map fit.

    def test_go_takeover_near_stop_or_before_passing_it_toward_boss(self):
        stop=np.array([3000,3000]);boss=np.array([3600,3000])
        self.assertFalse(near_staging([1000,3000],stop,boss))
        self.assertTrue(near_staging([2750,3000],stop,boss))
        self.assertTrue(near_staging([3400,3400],stop,boss))

    def test_joystick_route_can_pass_party_covered_ground_without_clicking_it(self):
        im=Image.open(Path(__file__).parent/'fixtures/dim-mine-party-route.png')
        nav=MapNavigator(assets()/'navigation/dim-mine.npz');view=nav.locate(im,None)
        leader=LeaderPosition();leader.locate(im,view,0);anchor=leader.locate(im,view,.1)
        self.assertIsNotNone(anchor)
        danger=np.zeros((im.height,im.width),np.uint8)
        plan=DodgePlan('candidate',danger,anchor,mapped_ground=view.walkable,screen_to_map=view.screen_to_map,purpose='preclear')
        goal=staging_point(nav,[52,59])
        self.assertIsNone(waypoint(im,plan,view,nav,goal,None,danger))
        result=waypoint(im,plan,view,nav,goal,None,danger,joystick=True)
        self.assertIsNotNone(result);plan.destination,plan.clickable_ground=result
        gesture=escape_gesture(im,plan);self.assertIsNotNone(gesture)
        self.assertLess(abs(gesture[0]-390),8)
        # Mapped steering must still reject a wall across that same segment.
        view.walkable[760:775,:]=0
        self.assertIsNone(escape_gesture(im,plan))

    def test_recorded_dim_entry_can_plan_a_joystick_step_without_clipping_corner(self):
        im=Image.open(Path(__file__).parent/'fixtures/dim-mine-entry.png')
        self.assertEqual(read_coordinates(im),(18,52))
        nav=MapNavigator(assets()/'navigation/dim-mine.npz');view=nav.locate(im,None)
        self.assertIsNotNone(view)
        leader=LeaderPosition();leader.locate(im,view,0);anchor=leader.locate(im,view,.1)
        self.assertIsNotNone(anchor)
        danger=np.zeros((im.height,im.width),np.uint8)
        plan=DodgePlan('candidate',danger,anchor,mapped_ground=view.walkable,screen_to_map=view.screen_to_map,purpose='preclear')
        result=waypoint(im,plan,view,nav,staging_point(nav,[52,59]),None,danger)
        self.assertIsNotNone(result)
        plan.destination,plan.clickable_ground=result
        # rc14 selected (302,900): its line cut two blocked pixels and the
        # gesture was rejected indefinitely instead of using a nearer point.
        self.assertIsNotNone(escape_gesture(im,plan))

    def test_missing_coordinates_report_wait_and_do_not_move_or_claim_clearance(self):
        from legion.engine import Runner,Stopped
        from test_runner import config,Device,FastControl
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[52,59]}})
        device=Device([scene()]);logs=[]
        runner=Runner(device,cfg,FastControl(),lambda kind,value:logs.append(value) if kind=='log' else None)
        runner.panel_policy.hidden=True;runner.ensure_combat_screen=lambda im:None
        runner.screen=Mock(side_effect=[scene(),Stopped()])
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.ones((1387,780),np.uint8),30,0)
        nav=Mock();nav.locate.return_value=view
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',return_value=None):
            with self.assertRaises(Stopped):runner.clear_approach(0)
        self.assertTrue(any('minimap coordinate' in row and 'retrying automatically' in row for row in logs))
        self.assertFalse(device.swipes or device.taps)

    def test_runner_staging_sends_only_joystick_then_returns_for_go(self):
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=1;return self.elapsed
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=Device([scene()]);runner=Runner(device,cfg,Clock());runner.panel_policy.hidden=True
        runner.ensure_combat_screen=lambda im:None
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(scene()))
        nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',return_value=(390,750)),patch('legion.preclear.enemy_bars',return_value=0):
            self.assertTrue(runner.clear_approach(0))
        self.assertEqual(device.taps,[]);self.assertEqual(len(device.swipes),1)
        self.assertEqual(device.swipes[0][-1],625)
        self.assertFalse(runner.in_combat)

    def test_unreadable_video_position_recovers_with_lossless_screens(self):
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=.5;return self.elapsed
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=Device([scene()]);logs=[]
        runner=Runner(device,cfg,Clock(),lambda k,v:logs.append(v) if k=='log' else None)
        runner.panel_policy.hidden=True;runner.ensure_combat_screen=lambda im:None
        runner.start_encounter=Mock()
        original=runner.position_screen;recovery=[]
        def fresh():
            recovery.append(1);return original()
        runner.position_screen=fresh
        view=MapView(np.float64([[1,0,0],[0,1,0]]),np.full((1387,780),255,np.uint8),30,0,np.asarray(scene()))
        nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=view
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.LeaderPosition.locate',side_effect=lambda *args:(390,750) if len(recovery)>=2 else None),\
             patch('legion.leader.read_coordinates',side_effect=lambda image:(6,12) if recovery else None),\
             patch('legion.preclear.enemy_bars',return_value=0):
            self.assertTrue(runner.clear_approach(0))
        self.assertGreaterEqual(len(recovery),2)
        self.assertTrue(any('lossless' in text for text in logs))
        runner.start_encounter.assert_not_called()
        # The fresh acquisition cancel precedes the confirmed-arrival stop;
        # neither is a guessed direction or an arena Go.
        self.assertEqual(len(device.swipes),2)
        self.assertTrue(all(swipe[:2]==swipe[2:4] for swipe in device.swipes))
        self.assertFalse(runner.in_combat)

    def test_optional_stop_does_not_wait_forever_for_unverifiable_position(self):
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        class Clock(FastControl):
            elapsed=0.
            def active_time(self):self.elapsed+=1;return self.elapsed
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=Device([scene()]);logs=[];ctrl=Clock()
        runner=Runner(device,cfg,ctrl,lambda k,v:logs.append(v) if k=='log' else None)
        runner.panel_policy.hidden=True;runner.ensure_combat_screen=lambda im:None
        nav=Mock(grid=np.ones((70,40),bool),cell_size=np.array([60,60]));nav.locate.return_value=None
        runner.start_encounter=Mock(side_effect=AssertionError('Readable nearby stop must not send Go'))
        with patch('legion.engine.navigator_for_config',return_value=nav),patch('legion.engine.boss_bar',return_value=False),\
             patch('legion.leader.read_coordinates',return_value=(6,12)):
            self.assertFalse(runner.clear_approach(0))
        self.assertLess(ctrl.elapsed,20);self.assertFalse(device.taps)
        self.assertEqual(len(device.swipes),1)
        self.assertEqual(device.swipes[0][:2],device.swipes[0][2:4])
        runner.start_encounter.assert_not_called()
        self.assertTrue(any('Mob clearance unverified' in text for text in logs))
        self.assertFalse(any('saw no framed enemy' in text for text in logs))

    def test_position_screen_bypasses_video_and_restores_state_after_stop(self):
        from legion.engine import Runner,Stopped
        from test_runner import config,Device,FastControl
        runner=Runner(Device([scene()]),config(),FastControl());runner.in_combat=True
        runner.adb.screenshot_raw=Mock(return_value=scene())
        runner.adb.screenshot=Mock(side_effect=AssertionError('Slow PNG capture on travel deadline'))
        runner.live_capture=Mock(status=None)
        runner.position_screen();runner.live_capture.latest.assert_not_called()
        runner.adb.screenshot_raw.assert_called_once()
        self.assertTrue(runner.in_combat)
        runner.control.stop.set()
        with self.assertRaises(Stopped):runner.position_screen()
        self.assertTrue(runner.in_combat)

    def test_runner_saved_skip_has_no_capture_or_input(self):
        from legion.engine import Runner
        from test_runner import config,Device,FastControl
        cfg=config();cfg.update(catalog_id='S_f1003',mob_stops={'f1003':{'5':None}})
        device=Device([scene()]);runner=Runner(device,cfg,FastControl())
        self.assertFalse(runner.clear_approach(5))
        self.assertEqual(device.index,0);self.assertFalse(device.swipes or device.taps)

    def test_stop_prevents_staging_input(self):
        from legion.engine import Runner,Stopped
        from test_runner import config,Device,FastControl
        cfg=config();cfg.update(catalog_id='f1003',mob_stops={'f1003':{'0':[6,12]}})
        device=Device([scene()]);control=FastControl();control.stop.set()
        runner=Runner(device,cfg,control)
        with self.assertRaises(Stopped):runner.clear_approach(0)
        self.assertFalse(device.swipes or device.taps)

    def test_travel_stop_and_wait_for_trailing_mobs(self):
        state=MobClearance([2000,1000]);state.travel_to([1000,1000])
        self.assertEqual(state.update([500,1000],0,3),'return')
        self.assertEqual(state.update([990,1000],1,2),'stop')
        state.input_stopped(1)
        self.assertEqual(state.update([1000,1000],2,0),'settle')
        self.assertEqual(state.update([1000,1000],7,0),'settle')
        state.update([1000,1000],8,1)
        self.assertEqual(state.update([1000,1000],9,0),'settle')
        for t in range(10,14):self.assertEqual(state.update([1000,1000],t,0),'settle')
        self.assertEqual(state.update([1000,1000],14,0),'cleared')

    def test_missing_position_drift_and_boss_do_not_claim_clearance(self):
        for kind in ('unknown','drift','boss'):
            state=MobClearance([2000,1000]);state.travel_to([1000,1000]);state.input_stopped(1)
            state.update([1000,1000],2,0)
            result=state.update(None if kind=='unknown' else [1300,1000] if kind=='drift' else [1000,1000],10,0,kind=='boss')
            self.assertNotEqual(result,'cleared')
        state=MobClearance([1000,1000]);self.assertEqual(state.update([950,1000],0,0),'too-close')

    def test_health_bar_frames_required_not_red_shapes_or_green_party_bars(self):
        im=Image.new('RGB',(780,1387),(140,140,140));d=ImageDraw.Draw(im)
        d.ellipse((220,500,520,800),fill=(220,20,20));self.assertEqual(enemy_bars(im,None),0)
        d.rectangle((200,420,300,430),fill='black');d.rectangle((202,422,297,427),fill=(210,40,35))
        self.assertEqual(enemy_bars(im,None),1)
        d.rectangle((200,420,300,430),fill='black');d.rectangle((202,422,297,427),fill=(20,210,35))
        self.assertEqual(enemy_bars(im,None),0)
