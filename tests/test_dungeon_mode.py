import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance

from legion.dungeon_mode import detect_dungeon_mode, dungeon_mode_evidence


FIXTURES = Path(__file__).parent / 'fixtures' / 'dungeon-mode'
BOUNDS = (550, 315, 758, 378)


def frame(name):
    # Exact recorded pixels at their measured canonical coordinates. The
    # excluded world/account regions have no role in this HUD recognizer.
    image = Image.new('RGB', (780, 1387), (85, 95, 90))
    with Image.open(FIXTURES / name) as label:
        image.paste(label, BOUNDS[:2])
    return image


class DungeonModeTests(unittest.TestCase):
    def test_recorded_explicit_labels_include_independent_frames(self):
        for mode, stamps in [('hero', ('060', '090', '150', '300', 'second-282', 'second-439')),
                             ('normal', ('005', '045', '095'))]:
            for stamp in stamps:
                with self.subTest(mode=mode, source=stamp):
                    image = frame(f'moonclaw-{mode}-{stamp}.png')
                    self.assertEqual(detect_dungeon_mode(image), ('f1004', mode))

    def test_confidence_is_explicit_and_pixels_are_not_mutated(self):
        image = frame('moonclaw-hero-090.png')
        before = image.tobytes()
        evidence = dungeon_mode_evidence(image)
        self.assertIsNotNone(evidence)
        self.assertEqual((evidence.family, evidence.mode), ('f1004', 'hero'))
        self.assertGreaterEqual(evidence.score, .93)
        self.assertLessEqual(evidence.mean_pixel_error, 18)
        self.assertEqual(image.tobytes(), before)
        with self.assertRaises(FrozenInstanceError):
            evidence.mode = 'normal'

    def test_missing_or_covered_labels_are_unknown(self):
        self.assertIsNone(detect_dungeon_mode(Image.new('RGB', (780, 1387))))
        self.assertIsNone(detect_dungeon_mode(frame('moonclaw-modal-second-440.png')))
        for mode in ('hero', 'normal'):
            image = frame(f'moonclaw-{mode}-' + ('060' if mode == 'hero' else '005') + '.png')
            ImageDraw.Draw(image).rectangle((585, 338, 652, 356), fill=(90, 80, 70))
            with self.subTest(mode=mode):
                self.assertIsNone(detect_dungeon_mode(image))

    def test_covered_hero_suffix_does_not_authorize_normal(self):
        image = frame('moonclaw-hero-060.png')
        # Independently visible '(Hero)' suffix, not a detector-derived box.
        ImageDraw.Draw(image).rectangle((665, 338, 724, 357), fill=(170, 139, 108))
        self.assertIsNone(detect_dungeon_mode(image))

    def test_dimmed_label_behind_an_overlay_is_unknown(self):
        image = frame('moonclaw-hero-060.png')
        # Correlation is unchanged by dimming, so this exercises the separate
        # ordinary-colour/brightness requirement rather than name recognition.
        dim = ImageEnhance.Brightness(image.crop(BOUNDS)).enhance(.72)
        image.paste(dim, BOUNDS[:2])
        self.assertIsNone(detect_dungeon_mode(image))

    def test_same_label_elsewhere_is_not_a_minimap_mode(self):
        image = Image.new('RGB', (780, 1387), (85, 95, 90))
        with Image.open(FIXTURES / 'moonclaw-hero-060.png') as label:
            image.paste(label, (40, 600))
        self.assertIsNone(detect_dungeon_mode(image))

    def test_another_complete_dungeon_name_is_unknown(self):
        self.assertIsNone(detect_dungeon_mode(frame('labregan-normal.png')))

    def test_conflicting_explicit_labels_are_unknown(self):
        image = Image.new('RGB', (780, 1387), (85, 95, 90))
        # Two complete positive templates in the allowed strip cannot select
        # either loot policy. This is an ambiguity control, not game footage.
        for mode, y in [('normal', 319), ('hero', 349)]:
            template = Path(__file__).parents[1] / 'assets' / 'dungeon-mode' / f'moonclaw-{mode}.png'
            with Image.open(template) as label:
                image.paste(label, (578, y))
        self.assertIsNone(detect_dungeon_mode(image))

    def test_noncanonical_or_clipped_viewports_are_unknown(self):
        image = frame('moonclaw-hero-060.png')
        self.assertIsNone(detect_dungeon_mode(image.resize((572, 1044))))
        self.assertIsNone(detect_dungeon_mode(image.crop((0, 0, 780, 800))))


if __name__ == '__main__':
    unittest.main()
