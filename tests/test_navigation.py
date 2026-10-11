import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from legion.avoidance import AvoidanceObserver, DodgeController, choose_destination, world_mask, warning_regions
from legion.config import assets
from legion.engine import Runner, RunError
from legion.navigation import MapNavigator, MapView, project_walkable, valid_transform, navigator_for_config
from test_avoidance import PANEL, scene
from test_runner import config, fixture, Device, FastControl


class MapTests(unittest.TestCase):
    def test_ragmar_faint_floor_patches_keep_map_through_warning(self):
        import time
        nav=MapNavigator(assets()/'navigation/rageabyss.npz')
        nav.hint=np.array([[.9616035,.000071,1102.5778],[-.000071,.9616035,2104.7489]])
        nav.hint_at=time.monotonic()
        view=nav.locate(fixture('rage-ragmar-short-scenery'),None)
        self.assertIsNotNone(view);self.assertEqual(view.method,'scenery')
        np.testing.assert_allclose(view.screen_to_map[:,2],[1125.5,2074.6],atol=2)
        self.assertIsNotNone(nav.locate(fixture('rage-ragmar-steady-scenery'),None))
        view=nav.locate(fixture('rage-ragmar-solo-warning'),None)
        self.assertIsNotNone(view)
        np.testing.assert_allclose(view.screen_to_map[:,2],[1128.7,2070.8],atol=2)
        nav.tracking=None
        self.assertIsNone(nav.locate(Image.new('RGB',(780,1387),(181,143,99)),None))

    def test_manual_ragmar_registers_upper_scenery_when_boss_hud_absent(self):
        from legion.navigation import registration_mask
        from legion.combat_panel import boss_bar
        from pathlib import Path
        image=Image.open(Path(__file__).parent/'fixtures/rage-manual-ragmar.png')
        self.assertFalse(boss_bar(image))
        mask=registration_mask(image.size,PANEL,image)
        self.assertTrue(mask[150,350]);self.assertFalse(mask[50,50]);self.assertFalse(mask[150,650])
        with patch('legion.combat_panel.boss_bar',return_value=True):
            covered=registration_mask(image.size,PANEL,image)
        self.assertFalse(covered[150,350])
        nav=MapNavigator(assets()/'navigation/rageabyss.npz')
        view=nav.locate(image,PANEL)
        self.assertIsNotNone(view)
        self.assertGreaterEqual(view.inliers,18)
        position=(view.screen_to_map@np.array([390,735,1]))/60
        self.assertLess(np.linalg.norm(position-[26.5,44.5]),1)
        self.assertIsNone(MapNavigator(assets()/'navigation/dim-mine.npz').locate(image,PANEL))

    def test_failed_coordinate_proposal_does_not_postpone_global_recovery(self):
        nav=MapNavigator(assets()/'navigation'/'rageabyss.npz')
        nav.coordinate_reference=(np.array([25,41]),np.array([[.958,0,1179.117],[0,.958,1811.036]]))
        image=Image.new('RGB',(780,1387),(160,125,85))
        with patch('legion.leader.read_coordinates',return_value=(26,44)), \
             patch.object(nav,'match_scenery',return_value=None), \
             patch.object(nav,'regional_reference',return_value=None), \
             patch.object(nav,'detector') as detector, \
             patch.object(nav,'full_detector') as full:
            detector.detectAndCompute.return_value=([],None)
            full.detectAndCompute.return_value=([],None)
            for now in (10.,10.25,10.5):
                with patch('legion.navigation.time.monotonic',return_value=now):
                    self.assertIsNone(nav.locate(image,None,prefer_recent=True))
            self.assertEqual(detector.detectAndCompute.call_count,3)
            with patch('legion.navigation.time.monotonic',return_value=11.):
                self.assertIsNone(nav.locate(image,None,prefer_recent=True))
            self.assertEqual(detector.detectAndCompute.call_count,4)
            self.assertEqual(nav.hint_at,10.)

    def test_recent_optical_hint_cannot_delay_recovery_of_expired_map_anchor(self):
        image=Image.new('RGB',(780,1387),(160,125,85))
        for matched_at,expected in [(7.9,True),(9.8,False)]:
            nav=MapNavigator(assets()/'navigation'/'snakebog.npz')
            nav.hint=np.eye(2,3);nav.hint_at=9.99
            nav.tracking=object();nav.tracking_at=matched_at
            with patch('legion.navigation.time.monotonic',return_value=10.), \
                 patch('legion.leader.read_coordinates',return_value=None), \
                 patch.object(nav,'track',return_value=None), \
                 patch.object(nav,'match_scenery',return_value=None), \
                 patch.object(nav,'regional_reference',return_value=None), \
                 patch.object(nav,'detector') as detector,patch.object(nav,'full_detector') as full:
                detector.detectAndCompute.return_value=([],None)
                full.detectAndCompute.return_value=([],None)
                self.assertIsNone(nav.locate(image,None,prefer_recent=True))
                self.assertEqual(detector.detectAndCompute.called,expected)

    def test_shifted_map_proposal_validates_edges_without_crop_padding(self):
        from pathlib import Path
        import time
        nav=MapNavigator(assets()/'navigation'/'rageabyss.npz')
        # A real coordinate proposal during Ragmar's approach. The correction
        # exposes scenery outside the original viewport on two edges.
        image=Image.open(Path(__file__).parent/'fixtures/rage-map-301.png')
        for hint in ([[.958,0,1239.117],[0,.958,1991.036]],
                     [[.958083,.000303,1194.931735],[-.000303,.958083,1935.80733]]):
            nav.reset();nav.coordinate_reference=None
            nav.hint=np.array(hint);nav.hint_at=time.monotonic()
            view=nav.locate(image,None,prefer_recent=True)
            self.assertIsNotNone(view)
            self.assertEqual(view.method,'scenery')
            np.testing.assert_allclose(view.screen_to_map[:,2],[1218.2,1963.7],atol=2)

    def test_minimap_proposal_recovers_sparse_rage_arena_with_verified_scenery(self):
        from pathlib import Path
        nav=MapNavigator(assets()/'navigation'/'rageabyss.npz')
        frame=lambda t:Image.open(Path(__file__).parent/f'fixtures/rage-map-{t}.png')
        self.assertIsNotNone(nav.locate(frame(265),None))
        # Coordinate changes propose the distant arena, but don't authorize it.
        view=nav.locate(frame(268),None)
        self.assertIsNotNone(view)
        nav.tracking=None
        view=nav.locate(frame(301),None)
        self.assertIsNotNone(view)
        self.assertEqual(view.method,'scenery')
        self.assertTrue(1200<view.screen_to_map[0,2]<1240)
        self.assertTrue(1940<view.screen_to_map[1,2]<1980)
        # Readable coordinates alone must never turn a blank view into a map.
        empty=Image.new('RGB',(780,1387),(160,125,85))
        empty.paste(frame(301).crop((580,280,725,313)),(580,280))
        nav.tracking=None
        self.assertIsNone(nav.locate(empty,None))

    def test_joystick_can_steer_toward_occluded_floor_but_never_through_a_wall(self):
        image=Image.new('RGB',(780,1387),'black')
        background=np.full((1387,780,3),170,np.uint8)
        danger=np.zeros((1387,780),np.uint8)
        cv2.circle(danger,(390,735),70,255,-1)
        for terrain,expected in ((255,'candidate'),(0,'blocked')):
            view=MapView(np.eye(2,3),np.full(danger.shape,terrain,np.uint8),30,0,background)
            observer=AvoidanceObserver(None,navigator=object(),joystick=True)
            with patch('legion.avoidance.visible_map_ground',side_effect=AssertionError('Joystick does not tap the ground')):
                plan=observer.update(image,1,fast_warning=danger,map_view=view,map_managed=True)
            self.assertEqual(plan.state,expected)
            self.assertIsNone(plan.clickable_ground)

    @classmethod
    def setUpClass(cls):
        cls.navigator=MapNavigator(assets()/'navigation'/'snakebog.npz')

    def test_real_scenery_aligns_with_minimap_position_and_terrain(self):
        view=self.navigator.locate(fixture('snakebog-scenery'),PANEL)
        self.assertIsNotNone(view)
        position=view.screen_to_map @ np.array([390,735,1])
        # Independently visible minimap coordinates in the source capture: (104,46).
        self.assertEqual(tuple(np.floor(position/60).astype(int)),(104,46))
        self.assertEqual(view.walkable[300,120],0)  # cliff
        self.assertEqual(view.walkable[300,450],255)  # stone floor
        self.assertLess(view.error,2.5)

    def test_camera_translation_is_recomputed(self):
        im=fixture('snakebog-scenery')
        first=self.navigator.locate(im,PANEL)
        shifted=Image.fromarray(cv2.warpAffine(np.asarray(im),np.float32([[1,0,-60],[0,1,45]]),im.size))
        second=self.navigator.locate(shifted,PANEL)
        self.assertIsNotNone(second)
        original=first.screen_to_map @ np.array([350,300,1])
        moved=second.screen_to_map @ np.array([290,345,1])
        self.assertLess(np.linalg.norm(original-moved),3)

    def test_blank_screen_does_not_reuse_previous_alignment(self):
        self.navigator.locate(fixture('snakebog-scenery'),PANEL)
        self.assertIsNone(self.navigator.locate(Image.new('RGB',(780,1387)),PANEL))

    def test_regional_search_uses_fresh_matches_and_expires_its_hint(self):
        nav=MapNavigator(assets()/'navigation'/'snakebog.npz')
        first=nav.locate(fixture('snakebog-scenery'),PANEL)
        shifted=Image.fromarray(cv2.warpAffine(np.asarray(fixture('snakebog-scenery')),
                               np.float32([[1,0,-30],[0,1,25]]),(780,1387)))
        nav.tracking_at-=3
        second=nav.locate(shifted,PANEL)
        self.assertIsNotNone(second)
        self.assertEqual(second.method,'regional')
        self.assertLess(np.linalg.norm(first.screen_to_map@np.array([350,300,1])-second.screen_to_map@np.array([320,325,1])),3)
        with patch('legion.navigation.time.monotonic',return_value=nav.hint_at+4):
            self.assertIsNone(nav.regional_reference((780,1387)))
        nav.reset()
        self.assertIsNone(nav.regional_reference((780,1387)))

    def test_fast_tracking_recomputes_transform_and_requires_absolute_refresh(self):
        nav=MapNavigator(assets()/'navigation'/'snakebog.npz')
        image=fixture('snakebog-scenery');first=nav.locate(image,PANEL)
        shifted=Image.fromarray(cv2.warpAffine(np.asarray(image),np.float32([[1,0,8],[0,1,-5]]),image.size))
        second=nav.locate(shifted,PANEL)
        self.assertEqual(second.method,'tracked')
        self.assertLess(np.linalg.norm(first.screen_to_map@np.array([350,300,1])-second.screen_to_map@np.array([358,295,1])),2)
        nav.tracking_at-=3
        third=nav.locate(shifted,PANEL)
        self.assertNotEqual(third.method,'tracked')
        nav.reset();self.assertIsNone(nav.tracking)

    def test_out_of_bounds_and_partial_edge_cells_are_blocked(self):
        grid=np.ones((2,2),bool)
        result=project_walkable(grid,(10,10),(15,15),np.float32([[1,0,-5],[0,1,-5]]),(30,30))
        self.assertEqual(result[0,0],0)
        self.assertEqual(result[19,19],255)
        self.assertEqual(result[20,20],0)

    def test_repeated_texture_cluster_and_rotated_fit_are_rejected(self):
        source=np.float32([(x,y) for x in range(0,300,30) for y in range(0,300,30)])
        selected=np.ones((len(source),1),np.uint8)
        identity=np.float32([[1,0,0],[0,1,0]])
        self.assertIsNotNone(valid_transform(source,source,identity,selected))
        self.assertIsNone(valid_transform(source*.1,source*.1,identity,selected))
        rotated=np.float32([[0,-1,0],[1,0,0]])
        self.assertIsNone(valid_transform(source,source@rotated[:,:2].T,rotated,selected))

    def test_off_and_other_dungeons_do_not_load_snakebog_map(self):
        self.assertIsNone(navigator_for_config({'catalog_id':'S_f1002','avoidance_mode':'Off'}))
        self.assertIsNone(navigator_for_config({'catalog_id':'f1006','avoidance_mode':'Dodge'}))


class MappedRouteTests(unittest.TestCase):
    def test_extra_ground_colour_evidence_preserves_existing_pink_detection(self):
        image=scene('circle');allowed=world_mask(image.size,PANEL)
        original=warning_regions(image,allowed)
        background=np.full((image.height,image.width,3),(235,195,115),np.uint8)
        combined=warning_regions(image,allowed,background,allowed)
        self.assertGreater(np.count_nonzero(original),2500)
        self.assertTrue(np.all(combined[original>0]>0))

    def test_recorded_algar_warning_requires_background_colour_comparison(self):
        warning=fixture('algar-warning-floor')
        normal=np.asarray(fixture('algar-normal-floor'))
        allowed=np.full((warning.height,warning.width),255,np.uint8)
        self.assertEqual(np.count_nonzero(warning_regions(warning,allowed)),0)
        self.assertGreater(np.count_nonzero(warning_regions(warning,allowed,normal,allowed)),2500)

    def test_unchanged_orange_ground_is_not_a_warning(self):
        normal=fixture('algar-normal-floor')
        allowed=np.full((normal.height,normal.width),255,np.uint8)
        self.assertEqual(np.count_nonzero(warning_regions(normal,allowed,np.asarray(normal),allowed)),0)

    def test_new_blue_spell_colour_is_not_a_red_warning(self):
        image=Image.new('RGB',(160,100),(80,80,220))
        normal=np.full((100,160,3),(230,185,110),np.uint8)
        allowed=np.full((100,160),255,np.uint8)
        self.assertEqual(np.count_nonzero(warning_regions(image,allowed,normal,allowed)),0)

    def test_static_map_colour_reference_is_bundled(self):
        nav=MapNavigator(assets()/'navigation'/'snakebog.npz')
        self.assertIsNotNone(nav.colour)
        view=nav.locate(fixture('snakebog-scenery'),PANEL)
        self.assertEqual(view.background.shape,(1387,780,3))

    def test_map_can_find_ground_hidden_by_spell_colours(self):
        im=scene('circle',ground=(15,175,150))
        allowed=world_mask(im.size,PANEL)
        danger=np.zeros((im.height,im.width),np.uint8);danger[610:820,300:500]=255
        ground=np.full_like(danger,255)
        target,whole=choose_destination(im,allowed,danger,(390,735),mapped_ground=ground)
        self.assertIsNotNone(target)
        self.assertTrue(whole)

    def test_warning_never_makes_a_wall_crossable(self):
        im=scene('circle');allowed=world_mask(im.size,PANEL)
        danger=np.zeros((im.height,im.width),np.uint8);danger[600:860,250:530]=255
        ground=np.full_like(danger,255)
        cv2.rectangle(ground,(360,705),(420,765),0,8)
        target,_=choose_destination(im,allowed,danger,(390,735),mapped_ground=ground)
        self.assertIsNone(target)

    def test_uncertain_map_alignment_does_not_fall_back_to_colour_guess(self):
        navigator=Mock();navigator.locate.return_value=None
        observer=AvoidanceObserver(PANEL,navigator=navigator)
        observer.update(scene(),0)
        plan=observer.update(scene('circle'),.3)
        self.assertEqual(plan.state,'blocked')
        self.assertIn('map position',plan.reason)
        self.assertEqual(DodgeController(PANEL).points(scene('circle'),plan,.4,.3),[])


class HeaderGuardTests(unittest.TestCase):
    def image(self):
        image=fixture('last-alive')
        image.paste(Image.new('RGB',(260,80)),(70,725))
        image.paste(fixture('obscured-dg-header'),(130,752))
        return image

    def test_recruitment_banner_with_visible_rows_is_accepted(self):
        runner=Runner(None,config(),FastControl())
        runner.ensure_dungeon_screen(self.image())

    def test_obscured_title_without_boss_rows_is_rejected(self):
        image=self.image();image.paste(Image.new('RGB',(360,215)),(0,790))
        with self.assertRaises(RunError):Runner(None,config(),FastControl()).ensure_dungeon_screen(image)

    def test_dimmed_panel_behind_menu_is_rejected(self):
        image=ImageEnhance.Brightness(self.image()).enhance(.45)
        with self.assertRaises(RunError):Runner(None,config(),FastControl()).ensure_dungeon_screen(image)

    def test_temporary_obstruction_retries_without_any_taps(self):
        cfg=config();cfg['avoidance_mode']='Preview'
        device=Device([Image.new('RGB',(780,1387)),fixture('last-dead')])
        runner=Runner(device,cfg,FastControl());runner.wait_for_boss(7,None)
        self.assertEqual(device.taps,[])
        self.assertGreaterEqual(device.index,3)

    def test_persistent_obstruction_returns_to_recovery_without_clicking(self):
        cfg=config();cfg['avoidance_mode']='Dodge'
        device=Device([Image.new('RGB',(780,1387))])
        runner=Runner(device,cfg,FastControl())
        with self.assertRaises(RunError):runner.wait_for_boss(7,None)
        self.assertEqual(device.index,4)
        self.assertEqual(device.taps,[])
