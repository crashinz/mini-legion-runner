import unittest
from legion.log_view import LogView,progress_message


class LogViewTests(unittest.TestCase):
    def test_diagnostics_do_not_replace_progress(self):
        view=LogView()
        for message in ('Avoidance check: clear; details', 'Capture delayed: reconnecting',
                        'Boss 6 avoidance summary: {}', 'Movement input (escape): joystick',
                        'Video freshness: {}', 'Warning timing: first confirmed flash'):
            self.assertFalse(view.append(message,message))
        self.assertEqual(len(view.progress),0)
        self.assertEqual(len(view.details),6)

    def test_progress_recovery_and_terminal_errors_remain_visible(self):
        for message in ('Boss 1/7: starting encounter.', 'Boss 6: defeated (skull confirmed).',
                        'Boss 6: solo chest sequence not verified; Automatic retry 1',
                        'Restart: Confirm', 'Completed dungeons: 1'):
            self.assertTrue(progress_message(message))
        view=LogView()
        self.assertTrue(view.append('Capture failed','Capture failed',important=True))

    def test_clear_removes_buffered_details_and_new_events_still_arrive(self):
        view=LogView();view.append('Boss 1: defeated','old')
        view.clear()
        self.assertFalse(view.progress);self.assertFalse(view.details)
        view.append('Boss 2: starting','new')
        self.assertEqual(list(view.progress),['new'])
        self.assertEqual(list(view.details),['new'])
