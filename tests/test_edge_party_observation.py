"""Observed edge followers affect planning without exposing HUD input targets."""
from dataclasses import replace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image, ImageDraw

from legion.avoidance import (AvoidanceObserver, DodgeController, DodgePlan,
    party_positions, warning_observation_mask, world_mask)
from legion.navigation import MapView
from legion.steering import refresh_escape


SIZE=(780,1387)
ANCHOR=(320,620)
FOLLOWER=(759,872)


def scene(constrained=False):
    # Synthetic geometry, not a claim that a recorded character follows an
    # inferred route. The bar itself uses the real green-fill/border detector.
    image=Image.new('RGB',SIZE,(155,155,155))
    draw=ImageDraw.Draw(image)
    draw.rectangle((738,699,779,708),fill=(25,25,25))
    draw.rectangle((738,702,779,705),fill=(50,220,70))
    ground=np.full((SIZE[1],SIZE[0]),255,np.uint8)
    if constrained:
        ground[:]=0
        # A short left corridor permits progress, but not a fabricated farther
        # left route. The remote follower stands on a connected broad platform.
        ground[600:642,149:]=255
        ground[600:1050,550:]=255
    view=MapView(np.float64([[1,0,0],[0,1,0]]),ground,80,0,
                 np.asarray(Image.new('RGB',SIZE,(155,155,155))))
    warning=np.zeros_like(ground)
    cv2.circle(warning,(750,760),30,255,-1)
    return image,view,warning


def observer():
    result=AvoidanceObserver(None,joystick=True)
    result.leader=Mock();result.leader.locate.return_value=ANCHOR
    return result


class EdgePartyObservationTests(unittest.TestCase):
    def test_floor_observation_does_not_authorize_hud_clicks(self):
        observed=warning_observation_mask(SIZE,None)
        allowed=world_mask(SIZE,None)
        self.assertTrue(observed[750,750])
        self.assertFalse(allowed[750,750])
        # Actual HUD slots: Alts Auto, Auto, inventory, minimap and shared chest.
        for x,y in ((650,850),(650,975),(750,1040),(650,300),(60,660)):
            with self.subTest(point=(x,y)):
                self.assertFalse(observed[y,x])
                self.assertFalse(allowed[y,x])
        image,view,warning=scene()
        for target in ((750,750),(650,850),(650,975),(60,500)):
            plan=DodgePlan('candidate',np.zeros_like(warning),ANCHOR,target,
                           mapped_ground=view.walkable,screen_to_map=view.screen_to_map)
            self.assertEqual(DodgeController(None).points(image,plan,10,10),[])
        panel=(.0,.48,1.,.70)
        self.assertFalse(warning_observation_mask(SIZE,panel)[750,750])

    def test_actual_remote_bar_and_confirmed_edge_warning_request_ground_escape(self):
        image,view,warning=scene()
        observed=warning_observation_mask(SIZE,None)
        self.assertFalse(party_positions(image,observed,ANCHOR))
        party=party_positions(image,observed,ANCHOR,max_distance=520)
        self.assertEqual(len(party),1)
        self.assertTrue(np.allclose(party[0],FOLLOWER,atol=2))
        self.assertFalse(party_positions(image,world_mask(SIZE,None),ANCHOR,max_distance=520))
        state=observer()
        plan=state.update(image,10,warning,view,captured=10,
                          raw_warning=np.zeros_like(warning),map_managed=True)
        self.assertTrue(state.diagnostic['near_party'])
        self.assertEqual(plan.state,'candidate')
        self.assertEqual(plan.party,party)
        self.assertNotEqual(plan.destination,ANCHOR)
        clearance=cv2.distanceTransform((plan.danger==0).astype(np.uint8),cv2.DIST_L2,5)
        px,py=party[0]
        tx,ty=np.asarray(party[0])+np.asarray(plan.destination)-np.asarray(ANCHOR)
        self.assertGreaterEqual(clearance[ty,tx]-clearance[py,px],40)
        x,y=plan.destination
        self.assertTrue(world_mask(SIZE,None)[y,x])
        self.assertEqual(DodgeController(None).points(image,plan,10.1,10),[plan.destination]*2)

    def test_short_safe_corridor_reports_progress_not_complete_formation_clearance(self):
        image,view,warning=scene(constrained=True)
        plan=observer().update(image,10,warning,view,captured=10,
                              raw_warning=np.zeros_like(warning),map_managed=True)
        self.assertEqual(plan.state,'candidate')
        self.assertLess(plan.destination[0],ANCHOR[0])
        self.assertFalse(plan.whole_party_clear)
        self.assertIn('followers still need rechecking',plan.reason)

    def test_final_refresh_rechecks_new_remote_follower_before_dispatch(self):
        image,view,warning=scene()
        danger=(cv2.distanceTransform((warning==0).astype(np.uint8),cv2.DIST_L2,5)<=90).astype(np.uint8)*255
        plan=DodgePlan('candidate',danger,ANCHOR,(270,620),party=(),whole_party_clear=True,
                       mapped_ground=view.walkable,screen_to_map=view.screen_to_map,
                       automatic_target=True,leader_verified=True)
        leader=Mock();leader.locate.return_value=ANCHOR
        diagnostic={}
        refreshed=refresh_escape(image,plan,view,10,image.copy(),10.1,None,leader,
                                 (.5,.53),diagnostic,validated_view=lambda *args:view)
        self.assertIsNone(refreshed)
        self.assertIn('formation',diagnostic['steering_refresh_blocked'])
        # A longer current route can make progress, but cannot retain the old
        # claim that the destination clears every observed formation offset.
        refreshed=refresh_escape(image,replace(plan,destination=(160,620)),view,10,
                                 image.copy(),10.1,None,leader,(.5,.53),
                                 validated_view=lambda *args:view)
        self.assertIsNotNone(refreshed)
        self.assertEqual(len(refreshed[0].party),1)
        self.assertTrue(np.allclose(refreshed[0].party[0],FOLLOWER,atol=2))
        self.assertFalse(refreshed[0].whole_party_clear)

    def test_unconfirmed_edge_pixels_do_not_drive_managed_input(self):
        image,view,warning=scene()
        state=observer()
        for at in (10,10.1):
            plan=state.update(image,at,map_view=view,captured=at,
                              raw_warning=warning,map_managed=True)
            self.assertEqual(plan.state,'checking')
            self.assertEqual(DodgeController(None).points(image,plan,at,at),[])


if __name__=='__main__':unittest.main()
