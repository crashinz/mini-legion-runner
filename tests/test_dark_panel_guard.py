"""Readable status rows must not be rejected for dark scenery behind DG Goal."""
from pathlib import Path
import unittest

from PIL import Image, ImageEnhance

from legion.engine import Runner, RunError
from test_runner import config, FastControl


class DarkPanelGuardTests(unittest.TestCase):
    def setUp(self):
        cfg = config()
        cfg['dungeon_template'] = None  # Moonclaw profile uses the shared DG Goal header.
        self.runner = Runner(None, cfg, FastControl())
        self.image = Image.new('RGB', (780, 1387))
        self.image.paste(Image.open(Path(__file__).parent/'fixtures/moonclaw-dark-panel.png'), (0, 720))

    def test_exact_recorded_dark_background_keeps_title_and_status_rows_readable(self):
        self.runner.ensure_dungeon_screen(self.image)

    def test_dimmed_modal_background_is_not_authorized(self):
        with self.assertRaises(RunError):
            self.runner.ensure_dungeon_screen(ImageEnhance.Brightness(self.image).enhance(.45))

    def test_bright_rows_without_title_are_not_a_panel(self):
        self.image.paste((0, 0, 0), (70, 720, 320, 790))
        with self.assertRaises(RunError):
            self.runner.ensure_dungeon_screen(self.image)

    def test_title_and_only_one_row_do_not_enable_fallback(self):
        self.image.paste((0, 0, 0), (0, 790, 365, 950))
        with self.assertRaises(RunError):
            self.runner.ensure_dungeon_screen(self.image)


if __name__ == '__main__':
    unittest.main()
