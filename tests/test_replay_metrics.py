import unittest
from replay_reactions import directional_intervals


class ReplayMetricsTests(unittest.TestCase):
    def test_centered_wait_and_releases_do_not_count_as_movement(self):
        events=[dict(kind='joystick_contact',seconds=t,action=a,x=x,y=100)
                for t,a,x in [(0,0,100),(.1,2,170),(.4,2,165),(.8,2,100),
                              (2,2,100),(3,2,30),(3.4,1,30),(4,0,100),(4.1,1,100)]]
        self.assertEqual(directional_intervals(events),[(.1,.8),(3,3.4)])
