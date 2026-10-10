"""Recorded quest turn-ins whose UI advances only on the visible controls."""
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from legion.quests import QuestRunner


FIXTURES = Path(__file__).parent / 'fixtures' / 'quests'
# Hand-annotated control interiors in these recorded fixtures. These do not use
# observe(), template match results, or the coordinates requested by the runner.
BOUNDS = {
    'npc': (162, 544, 418, 574),
    'complete': (278, 963, 484, 1030),
    'accept': (280, 950, 478, 1018),
    'reward': (313, 820, 462, 868),
    'ready': (24, 978, 214, 1004),
}


class QuestTransitionTests(unittest.TestCase):
    def test_ignored_reward_confirm_counts_once_before_accepting_next_repeat(self):
        frames = {}
        for name in ('npc', 'complete', 'accept', 'ready', 'reward-items', 'reward-items-more'):
            with Image.open(FIXTURES / f'{name}.png') as image:
                frames[name] = image.convert('RGB')
        clock = SimpleNamespace(now=0.)
        ui = SimpleNamespace(stage='npc', accepted=0, delivered=0, closed=0,
                             confirms=0, post_close_reads=0, ignored_at=None,
                             reads_after_ignored=0)
        inputs, events, accept_checks = [], [], []

        def check():
            self.assertLess(clock.now, 30., f'Quest stalled at {ui.stage}')

        def wait(seconds):
            check()
            clock.now += seconds

        def screenshot():
            check()
            clock.now += .25
            if ui.stage == 'reward':
                if ui.ignored_at is not None and ui.closed == 0:
                    ui.reads_after_ignored += 1
                return frames['reward-items' if ui.delivered == 1 else 'reward-items-more']
            if ui.stage == 'npc' and ui.closed:
                ui.post_close_reads += 1
            return frames[ui.stage]

        def tap(x, y):
            left, top, right, bottom = BOUNDS[ui.stage]
            if not (left <= x <= right and top <= y <= bottom):
                inputs.append(('ignored-outside-control', ui.stage, (x, y), clock.now))
                return
            stage = ui.stage
            inputs.append((stage, (x, y), clock.now))
            if stage == 'npc':
                ui.stage = 'complete' if ui.delivered == ui.accepted else 'accept'
            elif stage == 'complete':
                # An ignored confirmation must never cause another Complete
                # click to deliver the same quest's rewards a second time.
                self.assertEqual(ui.delivered, ui.accepted)
                ui.delivered += 1
                ui.stage = 'reward'
            elif stage == 'reward':
                ui.confirms += 1
                self.assertEqual(runner.policy.completed, ui.closed)
                if ui.confirms == 1:
                    ui.ignored_at = clock.now
                    return  # The correct click did not close the reward modal.
                ui.closed += 1
                ui.stage = 'npc'
                ui.post_close_reads = 0
            elif stage == 'accept':
                counts = [value for kind, value, _, _ in events if kind == 'quest_count']
                rewards = [value for kind, value, _, _ in events if kind == 'quest_rewards']
                self.assertEqual(counts, [ui.closed])
                self.assertEqual(len(rewards), ui.closed)
                self.assertEqual(runner.policy.completed, ui.closed)
                self.assertGreaterEqual(ui.post_close_reads, 2)
                accept_checks.append((ui.closed, runner.policy.completed))
                ui.accepted += 1
                # Objective travel is outside this handoff test; present the
                # recorded ready tracker once this repeat is actually accepted.
                ui.stage = 'ready'
            else:
                ui.stage = 'npc'

        def emit(kind, value):
            if kind in ('quest_count', 'quest_rewards'):
                self.assertEqual(ui.stage, 'npc')
                self.assertGreaterEqual(ui.post_close_reads, 2)
            events.append((kind, value, ui.stage, ui.closed))

        device = SimpleNamespace(screenshot=screenshot, tap=tap)
        control = SimpleNamespace(paused=threading.Event(), preview=threading.Event(),
                                  check=check, check_boundary=check, wait=wait,
                                  active_time=lambda: clock.now, finish_requested=False)
        runner = QuestRunner(device, {'quest_runs': 2, 'quest_teleport': False}, control, emit)
        with patch('legion.quests.time', SimpleNamespace(monotonic=lambda: clock.now)):
            runner.run()

        self.assertEqual([entry[0] for entry in inputs],
                         ['npc', 'complete', 'reward', 'reward', 'npc', 'accept',
                          'ready', 'npc', 'complete', 'reward'])
        self.assertGreater(ui.reads_after_ignored, 1)
        confirm_times = [entry[2] for entry in inputs if entry[0] == 'reward']
        self.assertGreaterEqual(confirm_times[1] - ui.ignored_at, 1.5)
        self.assertEqual((ui.delivered, ui.closed, ui.accepted), (2, 2, 1))
        self.assertEqual(accept_checks, [(1, 1)])
        self.assertEqual([value for kind, value, _, _ in events if kind == 'quest_count'], [1, 2])
        self.assertEqual([value for kind, value, _, _ in events if kind == 'quest_rewards'],
                         [dict(rep=50, bound_gold=10, blue_crystals=8),
                          dict(rep=75, bound_gold=25, blue_crystals=12)])
        self.assertTrue(runner.policy.done)
        self.assertEqual(runner.policy.completed, 2)
        self.assertEqual(ui.stage, 'npc')
        self.assertGreaterEqual(ui.post_close_reads, 2)


if __name__ == '__main__':
    unittest.main()
