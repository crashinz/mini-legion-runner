import copy
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from legion.config import assets, load, save
from legion.navigation import MapNavigator, MapView
from legion.positions import map_key
from legion.preclear import MobClearance, clearance_timing, encounter_point, staging_point


class MoonclawStopTests(unittest.TestCase):
    expected = {'0': [61, 51], '1': None, '2': None, '3': None,
                '4': [106, 58], '5': None, '6': None}

    def test_normal_and_hero_load_shared_optional_stops_in_catalog_order(self):
        catalog = json.loads((assets() / 'dungeons.json').read_text(encoding='utf8'))['dungeons']
        for catalog_id in ('f1004', 'S_f1004'):
            with self.subTest(catalog_id=catalog_id), tempfile.TemporaryDirectory() as folder, \
                    patch.dict(os.environ, {'MINILEGION_DATA': folder}):
                save({'catalog_id': catalog_id, 'clear_mobs': False})
                cfg = load()
                rows = cfg['mob_stops'][map_key(cfg)]
                self.assertEqual(rows, self.expected)
                bosses = next(row['bosses'] for row in catalog if row['id'] == catalog_id)
                self.assertEqual({bosses[int(i)]['name']: point for i, point in rows.items()
                                  if point is not None},
                                 {'Grom Howl': [61, 51], 'Caluso': [106, 58]})
                self.assertNotIn('S_f1004', cfg['mob_stops'])
                self.assertFalse(cfg['clear_mobs'])
                self.assertTrue(cfg['moonclaw_mob_stops_added'])
                self.assertEqual(load(), cfg)

    def test_migration_preserves_custom_stops_skips_and_unrelated_preferences(self):
        for clear_mobs in (False, True):
            with self.subTest(clear_mobs=clear_mobs), tempfile.TemporaryDirectory() as folder, \
                    patch.dict(os.environ, {'MINILEGION_DATA': folder}):
                stops = {'0': None, '1': [66, 49], '4': [104, 57], '6': None}
                original = {'catalog_id': 'S_f1004', 'clear_mobs': clear_mobs,
                            'selection_mode': 'skull_order', 'calibrated': True,
                            'iron_arm_clearing_added': True, 'dim_mob_stops_added': True,
                            'snake_korsen_direct_added': True, 'snake_vexis_stop_added': True,
                            'mob_stops': {'f1004': copy.deepcopy(stops), 'f1002': {'5': None}},
                            'boss_positions': {'f1004': {'4': {'enabled': False}}},
                            'waits': [[3, 7]], 'clear_mobs_distance': 16,
                            'solo_loot_tickets': False, 'activity': 'Quests'}
                save(original)
                cfg = load()
                self.assertEqual(cfg['mob_stops']['f1004'], dict(self.expected, **stops))
                for key, value in original.items():
                    if key != 'mob_stops':
                        self.assertEqual(cfg[key], value, key)
                self.assertEqual(cfg['mob_stops']['f1002'], original['mob_stops']['f1002'])
                # A later user edit or return to automatic mode must survive reload.
                cfg['mob_stops']['f1004']['4'] = None
                del cfg['mob_stops']['f1004']['0']
                save(cfg)
                again = load()
                self.assertIsNone(again['mob_stops']['f1004']['4'])
                self.assertNotIn('0', again['mob_stops']['f1004'])

    def test_selected_stops_have_existing_mapped_ground_without_boss_landmarks(self):
        nav = MapNavigator(assets() / 'navigation' / 'moonclaw.npz')
        for index, cell in ((0, [61, 51]), (4, [106, 58])):
            self.assertIsNone(encounter_point({'catalog_id': 'f1004'}, index))
            target = staging_point(nav, cell)
            self.assertIsNotNone(target, cell)
            self.assertLessEqual(np.linalg.norm(target - (np.array(cell) + .5) * nav.cell_size),
                                 np.linalg.norm(nav.cell_size))

    def test_runner_uses_explicit_checkpoint_when_no_encounter_landmark_exists(self):
        from legion.engine import Runner
        from test_joystick import scene
        from test_runner import Device, FastControl, config

        for catalog_id in ('f1004', 'S_f1004'):
            with self.subTest(catalog_id=catalog_id):
                cfg = config()
                cfg.update(catalog_id=catalog_id, mob_stops={'f1004': copy.deepcopy(self.expected)})
                image = scene()
                device = Device([image])
                runner = Runner(device, cfg, FastControl())
                runner.panel_policy.hidden = True
                runner.ensure_combat_screen = lambda frame: None
                view = MapView(np.float64([[1, 0, 0], [0, 1, 0]]),
                               np.full((1387, 780), 255, np.uint8), 30, 0, np.asarray(image))
                nav = Mock(grid=np.ones((70, 130), bool), cell_size=np.array([60, 60]))
                nav.locate.return_value = view
                with patch('legion.engine.navigator_for_config', return_value=nav), \
                        patch('legion.engine.boss_bar', return_value=False), \
                        patch('legion.leader.LeaderPosition.locate', return_value=(390, 500)), \
                        patch('legion.positions.grid_route', return_value=None) as route:
                    self.assertFalse(runner.clear_approach(4))
                route.assert_called_once()
                np.testing.assert_array_equal(route.call_args.args[2], [6390, 3510])
                self.assertFalse(device.taps or device.swipes)

    def test_explicit_skips_return_without_capture_or_input(self):
        from legion.engine import Runner
        from test_joystick import scene
        from test_runner import Device, FastControl, config

        cfg = config()
        cfg.update(catalog_id='S_f1004', mob_stops={'f1004': copy.deepcopy(self.expected)})
        device = Device([scene()])
        runner = Runner(device, cfg, FastControl())
        for index in (1, 2, 3, 5, 6):
            self.assertFalse(runner.clear_approach(index))
        self.assertEqual(device.index, 0)
        self.assertFalse(device.taps or device.swipes)


class CalusoClearanceTests(unittest.TestCase):
    @staticmethod
    def config(catalog_id='f1004', stop=(106, 58)):
        return {'catalog_id': catalog_id, 'mob_stops': {'f1004': {'4': stop}}}

    def arrived(self, now=320.):
        settle, quiet = clearance_timing(self.config(), 4)
        state = MobClearance([0, 0], settle=settle, quiet=quiet)
        point = [6390, 3510]
        state.travel_to(point)
        self.assertEqual(state.update(point, now, 1), 'stop')
        state.input_stopped(now)
        return state, point

    def test_policy_is_specific_to_normal_and_hero_caluso_saved_location(self):
        for catalog_id in ('f1004', 'S_f1004'):
            cfg = self.config(catalog_id, [106, 58])
            original = copy.deepcopy(cfg)
            self.assertEqual(clearance_timing(cfg, 4), (25, 10))
            for index in (0, 1, 2, 3, 5, 6):
                self.assertEqual(clearance_timing(cfg, index), (8, 5))
            self.assertEqual(cfg, original)
        for stop in (None, [105, 58], [106, 57], []):
            self.assertEqual(clearance_timing(self.config(stop=stop), 4), (8, 5))
        for catalog_id in ('f1001', 'f1002', 'S_f1003', 'f1005', 'T_f1004'):
            cfg = self.config(catalog_id)
            cfg['mob_stops'][catalog_id] = {'4': [106, 58]}
            self.assertEqual(clearance_timing(cfg, 4), (8, 5))
        self.assertEqual(clearance_timing({'catalog_id': 'f1004'}, 4), (8, 5))

    def test_recorded_lull_and_late_pack_require_final_ten_seconds_of_quiet(self):
        state, point = self.arrived()
        # Relative to arrival: combat ends at +4s, trailing pack at +9s,
        # and final combat ends at +21.5s. Supply continuous observations.
        for half in range(1, 43):
            now = 320 + half / 2
            enemies = now < 324 or now >= 329
            self.assertNotEqual(state.update(point, now, enemies), 'cleared', now)
            if now == 328.5:
                self.assertEqual(state.clear_since, 324)
            if now == 329:
                self.assertIsNone(state.clear_since)
        for half in range(43, 63):
            now = 320 + half / 2
            self.assertEqual(state.update(point, now, 0), 'settle', now)
        self.assertEqual(state.clear_since, 341.5)
        self.assertEqual(state.update(point, 351.5, 0), 'cleared')

    def test_arrival_minimum_still_applies_without_visible_late_pack(self):
        state, point = self.arrived()
        for second in range(1, 25):
            self.assertEqual(state.update(point, 320 + second, 0), 'settle')
        self.assertEqual(state.update(point, 345, 0), 'cleared')

    def test_observation_gap_cannot_count_as_final_quiet(self):
        state, point = self.arrived()
        for second in range(1, 22):
            self.assertNotEqual(state.update(point, 320 + second, 1), 'cleared')
        for half in range(43, 61):
            self.assertEqual(state.update(point, 320 + half / 2, 0), 'settle')
        # A pause or lost capture supplies no proof about the intervening mobs.
        self.assertEqual(state.update(point, 360, 0), 'settle')
        self.assertEqual(state.clear_since, 360)
        for second in range(361, 370):
            self.assertEqual(state.update(point, second, 0), 'settle')
        self.assertEqual(state.update(point, 370, 0), 'cleared')


if __name__ == '__main__':
    unittest.main()
