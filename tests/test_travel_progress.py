import unittest
from legion.preclear import TravelProgress


class TravelProgressTests(unittest.TestCase):
    def test_repeated_movement_without_distance_progress_expires(self):
        state=TravelProgress()
        self.assertFalse(state.stalled([1000,0],[0,0],0))
        self.assertFalse(state.stalled([990,0],[0,0],14))
        self.assertTrue(state.stalled([1005,0],[0,0],15))

    def test_actual_progress_renews_and_settling_resets(self):
        state=TravelProgress()
        state.stalled([1000,0],[0,0],0)
        self.assertFalse(state.stalled([900,0],[0,0],14))
        self.assertFalse(state.stalled([899,0],[0,0],25))
        state.reset()
        self.assertFalse(state.stalled([800,0],[0,0],60))
