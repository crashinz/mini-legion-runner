"""A reached leader waypoint is not proof that its followers escaped."""
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from legion.avoidance import DodgePlan
from legion.navigation import MapView
from legion.positions import PositionController


class FormationSettlingTests(unittest.TestCase):
    def setUp(self):
        self.image=Image.new('RGB',(780,1387),(180,180,185))
        self.ground=np.full((1387,780),255,np.uint8)
        self.view=MapView(np.eye(2,3),self.ground,30,0,np.asarray(self.image))
        self.nav=SimpleNamespace(grid=np.ones((70,40),bool),cell_size=np.array([20,20]))
        self.danger=np.zeros_like(self.ground)
        self.danger[500:700,400:600]=255

    def controller(self,profile=True):
        value=PositionController(None,self.nav,
            {'fight':[500,600],'escape':[200,500]} if profile else None,
            gather_enabled=True)
        value.update(self.image,DodgePlan('candidate',self.danger,(500,600),(200,500),
            party=((450,600),),leader_verified=True),self.view,0,warning_seen=0)
        return value

    def off(self,controller,at,leader,followers,verified=True):
        plan=DodgePlan('clear',np.zeros_like(self.ground),leader,
            party=followers,leader_verified=verified,screen_to_map=self.view.screen_to_map)
        return controller.update(self.image,plan,self.view,at,observed_warning=self.danger)

    def test_leader_at_goal_with_slow_follower_keeps_a_verified_outward_retreat(self):
        controller=self.controller()
        self.off(controller,1.,(200,500),((450,600),))
        continued=self.off(controller,2.3,(200,500),((450,600),))
        self.assertEqual(continued.state,'candidate')
        self.assertIsNotNone(continued.destination)
        # Independent rectangular-hazard distance: translating the formation
        # by the proposed movement must move the exposed follower outwards.
        movement=np.array(continued.destination)-np.array(continued.anchor)
        follower=np.array((450,600))+movement
        clearance=np.linalg.norm(np.maximum(np.maximum(np.array((400,500))-follower,
            follower-np.array((599,699))),0))
        self.assertGreaterEqual(clearance,80)
        self.assertGreater(np.linalg.norm(movement),60)
        self.assertIsNone(controller.arrived_at)

    def test_verified_clear_formation_settles_despite_clear_leader_drift(self):
        controller=self.controller()
        self.off(controller,1.,(200,500),((200,600),))
        for at,leader in ((2.3,(190,500)),(2.5,(180,510))):
            settled=self.off(controller,at,leader,((195,600),))
            self.assertEqual(settled.state,'holding')
            self.assertIsNone(settled.destination)

    def test_fresh_expansion_cannot_inherit_smaller_warning_arrival(self):
        controller=self.controller(profile=False)
        self.off(controller,1.,(200,500),((200,600),))
        self.assertIsNotNone(controller.arrived_at)
        larger=np.zeros_like(self.ground);larger[400:800,250:650]=255
        expanded=DodgePlan('candidate',larger,(200,500),(100,200),party=((240,600),),
            mapped_ground=self.ground,screen_to_map=self.view.screen_to_map,
            leader_verified=True,automatic_target=True)
        controller.update(self.image,expanded,self.view,2.,warning_seen=2.)
        continued=self.off(controller,2.3,(180,450),((240,600),))
        self.assertEqual(continued.state,'candidate')
        self.assertIsNotNone(continued.destination)
        self.assertIsNone(controller.arrived_at)

    def test_leader_drift_back_inside_clearance_resumes_escape(self):
        controller=self.controller()
        self.off(controller,1.,(200,500),((200,600),))
        unsafe=self.off(controller,2.3,(260,500),((200,600),))
        self.assertEqual(unsafe.state,'candidate')
        self.assertIsNotNone(unsafe.destination)
        self.assertLess(unsafe.destination[0],unsafe.anchor[0])
        self.assertIsNone(controller.arrived_at)

    def test_uncleared_follower_still_obeys_existing_retreat_expiry(self):
        controller=self.controller()
        self.off(controller,1.,(200,500),((450,600),))
        for at,expected in ((6.,'holding'),(8.,'clear')):
            plan=self.off(controller,at,(200,500),((450,600),))
            self.assertEqual(plan.state,expected)
            self.assertIsNone(plan.destination)
            self.assertEqual(controller.phase,'escape')

    def test_explicit_fight_position_keeps_its_arrival_behavior(self):
        controller=PositionController(None,self.nav,{'fight':[200,500],'escape':[100,400]})
        first=self.off(controller,0.,(200,500),())
        self.assertEqual(first.destination,(200,500))
        settled=self.off(controller,1.3,(200,500),())
        self.assertEqual(settled.state,'clear')
        self.assertIsNone(settled.destination)


if __name__=='__main__':unittest.main()
