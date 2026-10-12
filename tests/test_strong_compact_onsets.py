"""A strong raw floor transition can confirm one occluded follower rim."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from legion import avoidance
from legion.avoidance import warning_rings
from legion.navigation import MapView
from legion.warning_scan import FlashEvidence, RimOnsets


FIXTURES = Path(__file__).parent / 'fixtures'


class StrongCompactOnsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(FIXTURES / 'rudy-second-strong-onset.npz', allow_pickle=False) as data:
            cls.data = dict(data)

    def recorded(self, age=None, shift=0, mapped=True, data=None):
        data = self.data if data is None else data
        image = Image.fromarray(data['rgb'])
        at = float(data['captured'])
        view = MapView(data['matrix'], data['walkable'], 377, .065,
                       data['background'])
        detector = FlashEvidence(None)
        detector.rim_floor_size = image.size
        for old_at, matrix, clear in zip(data['clear_times'], data['clear_matrices'], data['clear_masks']):
            matrix = matrix.copy()
            matrix[0, 2] += shift
            detector.rim_floor.append((float(old_at) if age is None else at-age,
                                       matrix, clear.copy()))
        hit = detector.observe(image, at, SimpleNamespace(align=lambda *args: view if mapped else None),
                               floor_scan=False, ring_search=False)
        return detector, hit

    def test_recorded_delivered_rudy_frame_survives_replay_resize(self):
        with np.load(FIXTURES / 'rudy-delivered-strong-onset.npz', allow_pickle=False) as archive:
            data = dict(archive)
        original = RimOnsets.observe
        def ordinary_only(tracker, onsets, view, captured, size, anchor, strong_onsets=()):
            return original(tracker, onsets, view, captured, size, anchor)
        with patch.object(RimOnsets, 'observe', ordinary_only):
            _, previous = self.recorded(data=data)
        self.assertIsNone(previous)
        detector, hit = self.recorded(data=data)
        self.assertIsNotNone(hit)
        self.assertTrue(hit[595:601, 507:513].any(), 'Exposed genuine lower-right warning rim')
        self.assertEqual(detector.source_observations, (('ring', float(data['captured'])),))
        for kwargs in ({'age': .251}, {'age': -.05}, {'shift': 1000}, {'mapped': False}):
            with self.subTest(kwargs=kwargs):
                _, rejected = self.recorded(data=data, **kwargs)
                self.assertIsNone(rejected)

    def test_raw_count_and_continuity_tiers_have_independent_boundaries(self):
        # Isolate admission using independent raster locations per angle. The
        # recorded tests above separately exercise real proposal/sample geometry.
        shape = (60, 80)
        background = np.full((*shape, 3), 130, np.uint8)
        rgb = background.copy()
        index = np.arange(360*7).reshape(1, 360, 7)
        rgb.reshape(-1, 3)[index[0, :, 0]] = (210, 65, 65)
        allowed = np.full(shape, 255, np.uint8)
        geometry = (np.array([[40, 30, 30]], np.float32), index,
                    np.ones(index.shape, bool))
        cases = (
            (list(range(50))+list(range(56, 65)), False),  # 59 raw, run50
            (list(range(49))+list(range(55, 66)), False),  # 60 raw, run49
            (list(range(50))+list(range(56, 66)), True),   # 60 raw, run50
            (list(range(40))+list(range(44, 84)), True),   # original80/run40
            (list(range(39))+list(range(44, 83))+[87, 88], False),
            (list(range(335, 360))+list(range(25))+list(range(31, 41)), True),
        )
        with patch.object(avoidance.cv2, 'HoughCircles', return_value=np.array([[[40, 30, 30]]], np.float32)), \
             patch.object(avoidance.fixed_ring_geometry, '__wrapped__', return_value=geometry), \
             patch.object(avoidance, 'target_marker_pixels', return_value=np.zeros(shape, bool)):
            for angles, expected in cases:
                clear = np.zeros(shape, np.uint8)
                clear.ravel()[index[0, angles, 0]] = 255
                onsets, strong = [], []
                warning_rings(rgb, background, allowed, allowed, np.zeros(shape, bool),
                              .5, clear_before=clear, onsets=onsets,
                              search=False, strong_onsets=strong)
                self.assertTrue(onsets, 'Exercise an already-qualified ordinary proposal')
                self.assertEqual(bool(strong), expected, angles)

    def test_recorded_rudy_follower_rim_confirms_without_second_shape_observation(self):
        original = RimOnsets.observe
        def ordinary_only(tracker, onsets, view, captured, size, anchor, strong_onsets=()):
            return original(tracker, onsets, view, captured, size, anchor)
        with patch.object(RimOnsets, 'observe', ordinary_only):
            before, old_hit = self.recorded()
        self.assertIsNone(old_hit, 'The existing second-observation path misses this real pulse')
        self.assertTrue(before.onsets.history, 'The ordinary proposal exists before admission')
        detector, hit = self.recorded()
        self.assertIsNotNone(hit)
        self.assertTrue(hit.any())
        self.assertEqual(detector.source_observations, (('ring', 543.5),))
        self.assertEqual({row[0] for row in detector.onsets.history}, {543.5})
        self.assertEqual(detector.previous_at, None)
        # The recorded compact fit covers the exposed lower-right warning rim.
        self.assertTrue(hit[601:607, 513:519].any())

    def test_expired_future_and_unrelated_map_clear_cannot_confirm(self):
        for kwargs in ({'age': .251}, {'age': -.05}, {'shift': 1000}):
            with self.subTest(kwargs=kwargs):
                detector, hit = self.recorded(**kwargs)
                self.assertIsNone(hit)
                self.assertFalse(detector.source_observations)

    def test_missing_map_cannot_confirm(self):
        detector, hit = self.recorded(mapped=False)
        self.assertIsNone(hit)
        self.assertFalse(detector.source_observations)

    def test_recorded_zarcal_attack_keeps_second_observation_requirement(self):
        with np.load(FIXTURES / 'zarcal-compact-attack-onset.npz', allow_pickle=False) as d:
            onsets, strong = [], []
            rgb, background = d['rgb'], d['background']
            hot = (rgb[:, :, 0] > 235) & (rgb[:, :, 1] > 180) & (rgb[:, :, 1]-background[:, :, 1] > 25)
            glow = cv2.dilate(hot.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
            warning_rings(rgb, background, d['allowed'], d['walkable'], glow, .5,
                          d['seeds'], d['clear'], onsets, d['anchor'], strong_onsets=strong)
            self.assertTrue(onsets, 'Exercise the recorded attack proposal')
            self.assertFalse(strong, 'Raw evidence must not promote the known attack arc')
            size = (rgb.shape[1]*2, rgb.shape[0]*2)
            view = MapView(np.eye(2, 3), cv2.resize(d['walkable'], size), 40, 0,
                           cv2.resize(background, size))
            hit = RimOnsets().observe([(x*2, y*2, r*2) for x, y, r in onsets],
                                      view, 10, size, d['anchor']*2,
                                      [(x*2, y*2, r*2) for x, y, r in strong])
            self.assertFalse(hit.any())

    def test_strong_evidence_only_applies_to_its_current_proposal(self):
        view = SimpleNamespace(screen_to_map=np.eye(2, 3))
        proposal = [(475, 574, 60)]
        for strong, expected in (((), False), ([(476, 574, 60)], False), (proposal, True)):
            with self.subTest(strong=strong):
                hit = RimOnsets().observe(proposal, view, 10, (780, 1387), (390, 735), strong)
                self.assertEqual(bool(hit.any()), expected)
        self.assertFalse(RimOnsets().observe(proposal, None, 10, (780, 1387),
                                             (390, 735), proposal).any())


if __name__ == '__main__':
    unittest.main()
