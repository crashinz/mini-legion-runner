"""An independently valid map fit must be reachable during warning recovery."""
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from legion.navigation import navigator_for_config


FIXTURE=Path(__file__).parent/'fixtures/ed-van-first-cast-camera-step.npz'


class RecordedFeatureRecoveryTests(unittest.TestCase):
    def test_rejected_feature_probe_cannot_renew_recent_pose_on_blank_or_wrong_map(self):
        with np.load(FIXTURE,allow_pickle=False) as saved:data=dict(saved)
        wrong=Image.open(FIXTURE.parent/'ragmar-arena-long-shift.png').convert('RGB')
        for name,image in (('blank',Image.new('RGB',(780,1387))),('wrong-map',wrong)):
            with self.subTest(scene=name):
                nav=navigator_for_config(dict(avoidance_mode='Dodge',catalog_id='S_f1003'))
                matrix=data['matrix'];points=data['scenery_points'].astype(np.float32)
                nav.hint=matrix.copy();nav.hint_at=9.9;nav.tracking_at=9.8
                nav.tracking=(cv2.cvtColor(data['rgb'][0],cv2.COLOR_RGB2GRAY),points,
                    points@matrix[:,:2].T+matrix[:,2])
                with patch('legion.navigation.time.monotonic',return_value=10.), \
                        patch.object(nav,'match_features',wraps=nav.match_features) as features:
                    self.assertIsNone(nav.locate(image,None,prefer_recent=True,prefer_features=True))
                self.assertEqual(features.call_count,1)
                self.assertEqual(features.call_args.args[2],.6)
                self.assertEqual(nav.hint_at,9.9)
                self.assertEqual(nav.tracking_at,9.8)
                np.testing.assert_array_equal(nav.hint,matrix)

    def test_recorded_sparse_arena_keeps_faint_fallback_after_feature_probe_rejection(self):
        scenarios=[('ragmar-arena-shift',None,
            [[.9618821758782022,-.000939313780025673,1157.9099340515984],
             [.000939313780025673,.9618821758782022,1764.6507418699207]],20),
            ('ragmar-arena-long-shift',(.01282051282051282,.5695746214852199,.46153846153846156,.7209805335255948),
            [[.9615111138507514,-.0007890350714014121,1129.4509623974993],
             [.0007890350714014121,.9615111138507514,1663.9199691459507]],12)]
        for name,panel,matrix,minimum in scenarios:
            with self.subTest(scene=name):
                image=Image.open(FIXTURE.parent/(name+'.png')).convert('RGB')
                nav=navigator_for_config(dict(avoidance_mode='Dodge',catalog_id='S_f1001'))
                nav.hint=np.asarray(matrix);nav.hint_at=10.
                outcomes=[];original=nav.match_features
                def probe(*args,**kwargs):
                    result=original(*args,**kwargs);outcomes.append(result is not None);return result
                with patch('legion.navigation.time.monotonic',return_value=10.), \
                        patch.object(nav,'match_features',side_effect=probe), \
                        patch.object(nav,'match_scenery',wraps=nav.match_scenery) as patches:
                    view=nav.locate(image,panel,prefer_recent=True,prefer_features=True)
                self.assertEqual(outcomes,[False],'Exercise actual feature rejection before faint recovery')
                self.assertIsNotNone(view)
                self.assertEqual(view.method,'scenery')
                self.assertGreaterEqual(view.inliers,minimum)
                self.assertEqual([call.kwargs.get('faint',False) for call in patches.call_args_list],[False,True])
                np.testing.assert_allclose(view.screen_to_map@np.array([390,735,1])/60,[26.5,44.5],atol=.25)

    def test_failed_early_probe_does_not_repeat_small_global_or_remove_full_fallback(self):
        nav=navigator_for_config(dict(avoidance_mode='Dodge',catalog_id='S_f1003'))
        with patch.object(nav,'match_features',wraps=nav.match_features) as features:
            self.assertIsNone(nav.locate(Image.new('RGB',(780,1387)),None,prefer_features=True))
        self.assertEqual([(call.args[2],call.args[6]) for call in features.call_args_list],
                         [(.6,'global'),(1.,'global')])

    def test_recorded_camera_step_can_use_verified_features_before_recent_retry(self):
        with np.load(FIXTURE,allow_pickle=False) as saved:data=dict(saved)
        images=[Image.fromarray(rgb) for rgb in data['rgb']]
        panel=tuple(data['panel']) if data['panel'].size else None
        clock=[100.+float(data['times'][0])]

        def navigator():
            return navigator_for_config(dict(avoidance_mode='Dodge',catalog_id='S_f1003'))

        def warm_navigator():
            nav=navigator();matrix=data['matrix'];points=data['scenery_points'].astype(np.float32)
            clock[0]=100.+float(data['times'][0])
            nav.hint=matrix.copy();nav.hint_at=clock[0]
            nav.tracking=(cv2.cvtColor(data['rgb'][0],cv2.COLOR_RGB2GRAY),points,
                points@matrix[:,:2].T+matrix[:,2])
            # Preserve the actual rolling reference's original asset age.
            nav.tracking_at=100.+float(data['reference_origin'])
            clock[0]=100.+float(data['times'][1])
            view=nav.locate(images[1],panel,prefer_recent=True)
            self.assertIsNotNone(view,'The immediately preceding recorded frame must track')
            self.assertEqual(view.method,'tracked')
            clock[0]=100.+float(data['times'][2])
            return nav

        # Freeze only the policy clock: machine speed must not decide whether
        # the historical <.75-second retry branch is exercised by this fixture.
        with patch('legion.navigation.time.monotonic',side_effect=lambda:clock[0]):
            legacy=warm_navigator()
            with patch.object(legacy,'match_scenery',wraps=legacy.match_scenery) as patches:
                self.assertIsNone(legacy.locate(images[2],panel,prefer_recent=True))
            self.assertEqual([call.kwargs.get('faint',False) for call in patches.call_args_list],
                             [False,True],'Exercise both real patch attempts before the legacy deferral')

            recovery=warm_navigator()
            with patch.object(recovery,'match_scenery',wraps=recovery.match_scenery) as patches:
                view=recovery.locate(images[2],panel,prefer_recent=True,prefer_features=True)
            self.assertIsNotNone(view)
            self.assertEqual(view.method,'global')
            self.assertGreaterEqual(view.inliers,18)
            self.assertLess(view.error,1.)
            self.assertEqual([call.kwargs.get('faint',False) for call in patches.call_args_list],[False],
                             'The independently accepted fit precedes expensive faint-patch fallback')

            # A separate navigator with no warm hint independently verifies the
            # same world pose using the existing global registration path.
            cold=navigator().locate(images[2],panel,prefer_recent=True)
            self.assertIsNotNone(cold)
            self.assertEqual(cold.method,'global')
            probes=np.array([[0,0,1],[780,0,1],[0,1387,1],[780,1387,1],[390,735,1]])
            disagreement=np.linalg.norm(probes@view.screen_to_map.T-probes@cold.screen_to_map.T,axis=1)
            self.assertLess(float(disagreement.max()),1.,'Warm hint must not alter the independent map fit')


if __name__=='__main__':unittest.main()
