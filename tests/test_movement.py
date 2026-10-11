import unittest
import numpy as np
from legion.avoidance import DodgePlan
from legion.movement import MovementVerifier


def plan(offset=(0,0),mapped=True):
    return DodgePlan('candidate',np.zeros((100,100),np.uint8),(50,50),(90,50),
                     screen_to_map=np.float64([[1,0,offset[0]],[0,1,offset[1]]]) if mapped else None)


class MovementTests(unittest.TestCase):
    def test_taps_and_disappearing_warning_are_not_success(self):
        verifier=MovementVerifier();verifier.started(plan(),0)
        clear=plan();clear.state='clear'
        self.assertIsNone(verifier.observe(clear,1))
        self.assertIn('unverified',verifier.observe(clear,3.1))

    def test_requires_two_fresh_frames_moving_toward_target(self):
        verifier=MovementVerifier();verifier.started(plan(),0)
        self.assertIsNone(verifier.observe(plan((30,0)),.5))
        result=verifier.observe(plan((40,0)),1)
        self.assertIn('Movement observed',result)
        self.assertIn('damage avoidance remain unverified',result)
        self.assertIsNone(verifier.pending)

    def test_wrong_direction_jitter_or_missing_map_does_not_verify_movement(self):
        for after in [plan((-50,0)),plan((0,50)),plan((5,0)),plan(mapped=False)]:
            verifier=MovementVerifier();verifier.started(plan(),0)
            self.assertIsNone(verifier.observe(after,.5))
            self.assertIsNone(verifier.observe(after,1))
            self.assertIn('unverified',verifier.observe(after,3.1))

    def test_no_alignment_means_no_camera_claim(self):
        verifier=MovementVerifier();verifier.started(plan(mapped=False),0)
        self.assertIsNone(verifier.pending)

    def test_failure_stays_available_until_a_later_attempt_observes_progress(self):
        verifier=MovementVerifier();verifier.started(plan(),10)
        verifier.observe(plan(mapped=False),13.1)
        self.assertEqual(verifier.unverified_since,10)
        verifier.started(plan(),13.2)
        self.assertEqual(verifier.unverified_since,10, 'Another command is not proof of movement')
        verifier.observe(plan((30,0)),13.5)
        self.assertEqual(verifier.unverified_since,10)
        verifier.observe(plan((40,0)),13.7)
        self.assertIsNone(verifier.unverified_since)

    def test_fight_and_brief_wall_gathering_do_not_report_failed_escape(self):
        for purpose in ('fight','gather'):
            verifier=MovementVerifier();attempt=plan();attempt.purpose=purpose
            verifier.started(attempt,10)
            verifier.observe(attempt,13.1)
            self.assertIsNone(verifier.unverified_since)
