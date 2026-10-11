import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from legion.config import assets
from legion.navigation import MapNavigator, map_family, navigator_for_config


class NewDungeonMapTests(unittest.TestCase):
    def test_normal_and_hero_select_their_own_reference(self):
        for family in ('f1004', 'f1005'):
            for catalog_id in (family, 'S_' + family):
                with self.subTest(catalog_id=catalog_id):
                    self.assertEqual(map_family(catalog_id), family)
                    self.assertIsNotNone(navigator_for_config({'catalog_id': catalog_id, 'avoidance_mode': 'Dodge'}))
                    self.assertIsNone(navigator_for_config({'catalog_id': catalog_id, 'avoidance_mode': 'Off'}))
        self.assertIsNone(map_family('Dmj_f1004'))
        self.assertIsNone(map_family('f1006'))

    def test_recorded_scenery_matches_independently_visible_coordinates(self):
        # Source rectangles, timestamps and measured fixed-HUD transforms are
        # retained in moonclaw-labregan-map-provenance.json. These are not
        # screenshots stretched according to their outer recording dimensions.
        for family, stamp, coordinates in (
            ('moonclaw', 0, (24, 64)),
            ('moonclaw', 400, (108, 15)),
            ('labregan', 2, (50, 17)),
        ):
            with self.subTest(family=family, source_time=stamp):
                image = Image.open(Path(__file__).parent / f'fixtures/{family}-map-{stamp}.png')
                navigator = MapNavigator(assets() / f'navigation/{family}.npz')
                view = navigator.locate(image, None)
                self.assertIsNotNone(view)
                self.assertGreaterEqual(view.inliers, 18)
                self.assertLess(view.error, 2.5)
                position = view.screen_to_map @ np.array([390, 735, 1]) / 60
                # The minimap reports the character's integer logic cell;
                # (390,735) is a nominal screen anchor, not measured feet.
                # This sub-cell allowance is separate from the pixel fit
                # quality bound above and does not relax registration.
                np.testing.assert_allclose(position, np.array(coordinates) + .5, atol=.6)
                self.assertIsNone(navigator.locate(Image.new('RGB', image.size), None))

    def test_other_dungeon_scenery_cannot_register_as_labregan(self):
        image = Image.open(Path(__file__).parent / 'fixtures/moonclaw-map-400.png')
        self.assertIsNone(MapNavigator(assets() / 'navigation/labregan.npz').locate(image, None))


if __name__ == '__main__':
    unittest.main()
