"""Recorded Sorrow quests and input-sensitive reward/reaccept handoffs.

Desktop Dragon captures stop above the footer. Their exact visible crops test
dialog recognition only; no missing world screen is synthesized as evidence.
"""
from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from legion.quests import (Action, Observation, QuestPolicy, QuestRunner, labels,
                           observe, same_title)
from legion.vision import normalized


ROOT = Path(__file__).parent / 'fixtures' / 'quest_sorrow'


def frame(name, native=False):
    with Image.open(ROOT / f'{name}.png') as image:
        image = image.convert('RGB')
    return image if native else normalized(image)


class SorrowQuestTests(unittest.TestCase):
    def test_dragon_portrait_is_not_part_of_the_verified_details_title(self):
        complete = observe(frame('dragon-complete'))
        accept = observe(frame('dragon-accept'))
        self.assertIsNotNone(complete.complete)
        self.assertIsNotNone(accept.accept)
        self.assertEqual((len(complete.labels), len(accept.labels)), (1, 1))
        self.assertGreater(complete.labels[0].box[0], 170)
        self.assertTrue(same_title(complete.labels[0].mask, accept.labels[0].mask))
        self.assertFalse(complete.labels[0].link)
        self.assertIsNone(QuestPolicy().next(complete, 0))
        # Explicitly preselected identity: these partial recordings cannot
        # establish a world/NPC start, but must preserve identity through details.
        policy = QuestPolicy(limit=2)
        policy.target = complete.labels[0].mask.copy()
        policy.phase = 'details'
        action = policy.next(complete, 0)
        self.assertEqual(action.kind, 'complete')
        policy.sent(action, 0)
        self.assertIsNone(policy.next(accept, 10))  # No unverified extra repeat.
        reward = observe(frame('dragon-reward'))
        action = policy.next(reward, 12)
        self.assertEqual(action.kind, 'confirm')
        policy.sent(action, 12)
        self.assertIsNone(policy.next(accept, 14))
        self.assertEqual(policy.completed, 0)
        self.assertEqual(policy.next(accept, 15).kind, 'accept')
        self.assertEqual(policy.completed, 1)

    def test_wolf_identity_survives_tracker_both_npc_icons_and_both_details(self):
        ready = observe(frame('wolf-ready'))
        self.assertTrue(ready.world)
        self.assertEqual(len(ready.labels), 1)
        self.assertTrue(ready.labels[0].ready)
        for name in ('wolf-npc-complete', 'wolf-npc-accept', 'wolf-complete', 'wolf-accept'):
            with self.subTest(name=name):
                obs = observe(frame(name))
                self.assertEqual(len(obs.labels), 1)
                self.assertTrue(same_title(ready.labels[0].mask, obs.labels[0].mask))
                self.assertEqual(obs.labels[0].link, '-npc-' in name)
        self.assertIsNotNone(observe(frame('wolf-complete')).complete)
        self.assertIsNotNone(observe(frame('wolf-accept')).accept)
        self.assertIsNone(QuestPolicy().next(observe(frame('wolf-accept')), 0))
        self.assertEqual(QuestPolicy().next(ready, 0).kind, 'return')

    def test_recorded_green_wolf_progress_is_not_a_completed_objective(self):
        # Only move the recorded tracker pixels onto a known-height canvas for
        # this labels-only test. The partial screenshot has no usable footer;
        # this composition does NOT test or claim world-screen recognition.
        partial = frame('wolf-working-partial')
        canvas = Image.new('RGB', (780, 1400), (70, 65, 50))
        canvas.paste(partial, (0, 0))
        quests = labels(canvas, world=True)
        self.assertEqual(len(quests), 1)
        self.assertFalse(quests[0].ready)
        # The client colors the current count green even before 20/20. A
        # larger green count must not accidentally become a return command.
        ready_image = frame('wolf-ready')
        draw = ImageDraw.Draw(ready_image)
        draw.rectangle((0, 1005, 235, 1067), fill=(60, 60, 50))
        draw.text((5, 1010), 'Slay Moon Werewolf 19/20',
                  font=ImageFont.load_default(size=18), fill=(40, 240, 45))
        obs = observe(ready_image)
        self.assertEqual(len(obs.labels), 1)
        self.assertFalse(obs.labels[0].ready)
        policy = QuestPolicy()
        policy.sent(policy.next(obs, 0), 0)
        self.assertIsNone(policy.next(obs, 2))
        self.assertEqual(policy.next(observe(frame('wolf-ready')), 3).kind, 'return')

    def test_unknown_blue_names_and_other_selected_quests_are_rejected(self):
        image = frame('wolf-npc-accept')
        draw = ImageDraw.Draw(image)
        draw.rectangle((150, 528, 355, 568), fill=(140, 122, 70))
        draw.text((158, 535), 'Other trouble', font=ImageFont.load_default(size=23),
                  fill=(71, 164, 255))
        draw.line((158, 561, 345, 561), fill=(71, 164, 255), width=2)
        self.assertFalse(observe(image).labels)
        policy = QuestPolicy()
        policy.sent(policy.next(observe(frame('wolf-ready')), 0), 0)
        self.assertIsNone(policy.next(observe(frame('dragon-complete')), 2))
        self.assertIsNone(policy.next(observe(frame('dragon-accept')), 4))
        ambiguous = observe(frame('wolf-npc-complete'))
        ambiguous.labels *= 2
        self.assertIsNone(QuestPolicy().next(ambiguous, 0))
        self.assertIsNone(policy.next(ambiguous, 6))
        self.assertFalse(observe(frame('wolf-reward')).labels)

    def test_teleport_is_one_use_and_bound_to_the_selected_route(self):
        from test_quests import fixture
        working = observe(fixture('working'))
        prompt = observe(fixture('teleport'))
        policy = QuestPolicy()
        policy.sent(policy.next(working, 0), 0)
        first = policy.next(prompt, .4)
        self.assertEqual(first.kind, 'teleport')
        policy.sent(first, .4)
        for timestamp in (2, 15, 45, 59):
            self.assertIsNone(policy.next(prompt, timestamp))
        # A new route click can authorize one new prompt; a readable different
        # quest invalidates it instead of sending the old route back and forth.
        policy.sent(Action('follow', working.labels[0].point), 60)
        wrong = observe(frame('wolf-ready'))
        wrong.teleport = prompt.teleport
        self.assertIsNone(policy.next(wrong, 62))
        self.assertIsNone(policy.next(prompt, 64))
        policy.sent(Action('follow', working.labels[0].point), 65)
        self.assertEqual(policy.next(prompt, 65.4).kind, 'teleport')

    def test_two_wolf_turn_ins_advance_only_on_the_actual_visible_controls(self):
        # Hand-annotated native interiors; no observe() output defines the UI.
        bounds = {'wolf-ready': (15, 735, 122, 752),
                  'wolf-npc-complete': (123, 393, 270, 426),
                  'wolf-complete': (207, 704, 353, 750),
                  'wolf-reward': (234, 611, 343, 649),
                  'wolf-npc-accept': (115, 393, 260, 418),
                  'wolf-accept': (204, 716, 351, 761)}
        frames = {name: frame(name, native=True) for name in bounds}
        clock = SimpleNamespace(now=0.)
        ui = SimpleNamespace(stage='wolf-ready', delivered=0, closed=0,
                             accepted=0, after_close=0)
        inputs, events = [], []

        def check():
            self.assertLess(clock.now, 35, f'Stalled at {ui.stage}')

        def wait(seconds):
            check()
            clock.now += seconds

        def screenshot():
            check()
            clock.now += .3
            if ui.stage == 'wolf-npc-accept':
                ui.after_close += 1
            return frames[ui.stage]

        def tap(x, y):
            left, top, right, bottom = bounds[ui.stage]
            self.assertTrue(left <= x <= right and top <= y <= bottom,
                            (ui.stage, x, y))
            inputs.append(ui.stage)
            if ui.stage == 'wolf-ready':
                ui.stage = 'wolf-npc-complete'
            elif ui.stage == 'wolf-npc-complete':
                ui.stage = 'wolf-complete'
            elif ui.stage == 'wolf-complete':
                self.assertEqual(ui.delivered, ui.accepted)
                ui.delivered += 1
                ui.stage = 'wolf-reward'
            elif ui.stage == 'wolf-reward':
                self.assertEqual(runner.policy.completed, ui.closed)
                ui.closed += 1
                ui.after_close = 0
                ui.stage = 'wolf-npc-accept'
            elif ui.stage == 'wolf-npc-accept':
                self.assertEqual(runner.policy.completed, ui.closed)
                self.assertGreaterEqual(ui.after_close, 2)
                ui.stage = 'wolf-accept'
            else:
                self.assertEqual(runner.policy.completed, 1)
                ui.accepted += 1
                # Combat is outside this handoff test. The completed recorded
                # tracker appears only after the new Accept input is delivered.
                ui.stage = 'wolf-ready'

        def emit(kind, value):
            if kind in ('quest_count', 'quest_rewards'):
                self.assertEqual(ui.stage, 'wolf-npc-accept')
                self.assertGreaterEqual(ui.after_close, 2)
                events.append((kind, value))

        control = SimpleNamespace(paused=threading.Event(), preview=threading.Event(),
                                  check=check, check_boundary=check, wait=wait,
                                  active_time=lambda: clock.now, finish_requested=False)
        runner = QuestRunner(SimpleNamespace(screenshot=screenshot, tap=tap),
                             {'quest_runs': 2, 'quest_teleport': False}, control, emit)
        with patch('legion.quests.time', SimpleNamespace(monotonic=lambda: clock.now)):
            runner.run()
        self.assertEqual(inputs, ['wolf-ready', 'wolf-npc-complete', 'wolf-complete',
                                  'wolf-reward', 'wolf-npc-accept', 'wolf-accept',
                                  'wolf-ready', 'wolf-npc-complete', 'wolf-complete',
                                  'wolf-reward'])
        self.assertEqual([v for k, v in events if k == 'quest_count'], [1, 2])
        self.assertEqual([v for k, v in events if k == 'quest_rewards'],
                         [dict(rep=100, bound_gold=20, blue_crystals=15)] * 2)
        self.assertEqual((ui.delivered, ui.closed, ui.accepted), (2, 2, 1))


if __name__ == '__main__':
    unittest.main()
