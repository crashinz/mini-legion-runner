"""Use an independently published frame without repeating camera analysis."""
from types import SimpleNamespace
from unittest.mock import Mock,patch
import unittest
import numpy as np
from PIL import Image
from legion.engine import RunError,SetupError
from legion.warning_scan import ScanFrame
import test_steering


class RegisteredWarningRefreshTests(unittest.TestCase):
    def setUp(self):
        test_steering.RunnerSteeringTests.setUp(self)
        r=self.runner
        r.fast_map_view=self.view;r.fast_warning_mask=self.plan.danger
        r.warning_observed_at=9.9;r.last_scan_frame=r.last_video_frame=10.
        self.raw=np.zeros_like(self.plan.danger);self.raw[600:605,300:305]=255
        self.sample=ScanFrame(self.fresh,10.25,self.fresh,self.plan.danger.copy(),self.view,9.9,True,self.raw)
        r.warning_scanner=SimpleNamespace(sample=Mock(return_value=self.sample))

    def refresh(self):
        with patch('legion.engine.time.monotonic',return_value=10.4),patch('legion.defeat.defeat_screen',return_value=None):
            return self.runner.refresh_warning_frame(self.old)

    def test_published_registered_pixels_preserve_warning_source_clock(self):
        r=self.runner
        with patch('legion.steering.refresh_warning_view') as register:
            result=self.refresh()
        self.assertIs(result,self.sample.image)
        self.assertIs(r.fast_map_view,self.sample.view)
        self.assertIs(r.fast_warning_mask,self.sample.mask)
        self.assertIs(r.fast_raw_warning,self.raw)
        self.assertEqual(r.capture_started,10.25)
        self.assertEqual(r.warning_observed_at,9.9)
        self.assertEqual(r.last_scan_frame,10.25)
        self.assertEqual(r.last_video_frame,10.25)
        self.assertTrue(r.warning_refresh_registered)
        register.assert_not_called();r.live_capture.latest.assert_not_called()
        r.ensure_combat_screen.assert_called_once_with(self.fresh)
        r.held_joystick.steer.assert_not_called()

    def test_unusable_published_samples_keep_existing_raw_refresh(self):
        for field,value in [('view',None),('mask',None),('mask',np.zeros_like(self.plan.danger)),
                            ('captured',10.),('captured',9.9),('captured',10.1),
                            ('captured',10.5),('image',Image.new('RGB',(10,10)))]:
            with self.subTest(field=field,value=str(value)[:20]):
                self.setUp();setattr(self.sample,field,value)
                with patch('legion.steering.refresh_warning_view',return_value=(self.view,self.plan.danger)) as register:
                    self.assertIs(self.refresh(),self.fresh)
                register.assert_called_once()
                self.assertFalse(self.runner.warning_refresh_registered)
                self.assertFalse(self.runner.fast_raw_warning.any())

    def test_published_warning_still_checks_death_menu_and_layout(self):
        r=self.runner
        with patch('legion.engine.time.monotonic',return_value=10.4),patch('legion.defeat.defeat_screen',return_value='death'):
            with self.assertRaises(RunError):r.refresh_warning_frame(self.old)
        r.held_joystick.release.assert_called_once()
        for mode in ('menu','layout'):
            with self.subTest(mode=mode):
                self.setUp();r=self.runner
                if mode=='menu':r.ensure_combat_screen.side_effect=RunError('menu')
                else:r.ensure_combat_screen.side_effect=lambda image:setattr(r.panel_policy,'hidden',True)
                if mode=='menu':
                    with self.assertRaises(RunError):self.refresh()
                else:
                    self.assertIsNone(self.refresh())
                    self.assertIsNone(r.fast_map_view);self.assertIsNone(r.fast_warning_mask)
                r.held_joystick.release.assert_called_once()
                r.held_joystick.steer.assert_not_called()

    def test_native_resolution_change_rejects_registered_sample(self):
        self.sample.native=Image.new('RGB',(900,1600))
        with self.assertRaises(SetupError):self.refresh()
        self.runner.held_joystick.release.assert_called_once()


if __name__=='__main__':unittest.main()
