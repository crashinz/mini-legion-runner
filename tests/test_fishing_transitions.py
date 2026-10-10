"""Recorded fishing UI with action-sensitive Pull and reward transitions."""
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from legion.fishing import FishingRunner


FIXTURES = Path(__file__).parent / 'fixtures' / 'fishing'
# Hand-annotated interiors from the recorded pixels, independent of Vision/find
# and of the coordinates returned by the runner. The b.npz Pull crop's original
# screen offset is (550, 940); reward.png retains its original screen coordinates.
PULL_BOUNDS = (582, 990, 656, 1060)
CONFIRM_BOUNDS = (314, 824, 466, 871)


def inside(point, bounds):
    x, y = point
    left, top, right, bottom = bounds
    return left <= x <= right and top <= y <= bottom


class FishingTransitionTests(unittest.TestCase):
    def test_ignored_first_confirm_retries_without_recounting_or_another_pull(self):
        with np.load(FIXTURES / 'b.npz') as data:
            frames = []
            for crop in np.cumsum(data['delta'], axis=0, dtype=np.uint8):
                rgb = np.zeros((int(data['height']), 780, 3), np.uint8)
                rgb[540:850, 420:515] = crop
                rgb[940:1120, 550:710] = data['pull']
                frames.append(Image.fromarray(rgb))
        with Image.open(FIXTURES / 'reward.png') as image:
            reward = image.convert('RGB')
        with Image.open(FIXTURES / 'free.png') as image:
            menu = image.convert('RGB')

        clock = SimpleNamespace(now=10.)
        ui = SimpleNamespace(phase='gauge', frame=0, confirms=0, reward_reads=0,
                             ignored_at=None, reads_at_ignore=None, menu_observed=False)
        inputs, events, closures = [], [], []

        def latest(**kwargs):
            # Preserve recorded moving-gauge cadence; the static reward can be
            # polled less frequently without changing its observed state.
            clock.now += 1 / 30 if ui.phase == 'gauge' else .1
            self.assertLess(clock.now, 25., 'Fishing did not close its reward after valid inputs')
            if ui.phase == 'gauge':
                image = frames[min(ui.frame, len(frames) - 1)]
                ui.frame += 1
            elif ui.phase == 'reward':
                ui.reward_reads += 1
                image = reward
            else:
                ui.menu_observed = True
                image = menu
            return image, clock.now - .04

        def tap(x, y):
            point = (x, y)
            if ui.phase == 'gauge' and inside(point, PULL_BOUNDS):
                inputs.append(('pull', point, clock.now))
                ui.phase = 'reward'
            elif ui.phase == 'reward' and inside(point, CONFIRM_BOUNDS):
                inputs.append(('confirm', point, clock.now))
                ui.confirms += 1
                if ui.confirms == 1:
                    # Android accepted the command but the modal did not close.
                    ui.ignored_at = clock.now
                    ui.reads_at_ignore = ui.reward_reads
                else:
                    ui.phase = 'menu'
            else:
                # A wrong coordinate never advances this simulated game.
                inputs.append(('ignored-outside-control', point, clock.now))

        feed = SimpleNamespace(reconnections=0, error=None,
                               status='Capture: direct framed LDPlayer video.',
                               latest=latest, tap=tap)
        feed.close = Mock(side_effect=lambda: closures.append(
            (ui.phase, ui.menu_observed, runner.policy.done)))
        control = SimpleNamespace(paused=threading.Event(), preview=threading.Event(),
                                  check=lambda: None, check_boundary=lambda: None,
                                  wait=lambda _: None, active_time=lambda: clock.now,
                                  finish_requested=False)
        adb = Mock()
        adb.screenshot.return_value = frames[0]
        runner = FishingRunner(adb, {'fishing_runs': 1}, control,
                               lambda kind, value: events.append((kind, value, ui.phase)))
        with patch('legion.fishing.FastCapture', return_value=feed), \
             patch('legion.fishing.time', SimpleNamespace(monotonic=lambda: clock.now)):
            runner.run()

        self.assertEqual([kind for kind, _, _ in inputs], ['pull', 'confirm', 'confirm'])
        self.assertGreaterEqual(inputs[1][2] - inputs[0][2], 5.)
        self.assertGreater(inputs[2][2] - ui.ignored_at, 1.)
        self.assertGreater(ui.reward_reads, ui.reads_at_ignore)
        self.assertEqual((runner.policy.pulls, runner.policy.catches, runner.policy.failures), (1, 1, 0))
        self.assertEqual([(value, phase) for kind, value, phase in events if kind == 'fishing_count'],
                         [(1, 'reward')])
        self.assertEqual(closures, [('menu', True, True)])
        finished = [phase for kind, value, phase in events
                    if kind == 'log' and value.startswith('Fishing finished:')]
        self.assertEqual(finished, ['menu'])
        feed.close.assert_called_once()
        adb.tap.assert_not_called()


if __name__ == '__main__':
    unittest.main()
