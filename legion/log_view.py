"""Separate run progress from detailed diagnostics without losing the disk log."""
from collections import deque
import re

DIAGNOSTIC_PREFIXES = (
    'Avoidance', 'Capture', 'Video freshness:', 'Fast warning',
    'Background map tracking:', 'DG Goal ', 'Movement ', 'Warning ',
    'Character health', 'Combat timing:', 'Go approach ', 'Preferred retreat',
    'Reverse route', 'Local avoidance snapshots', 'Fight ended before movement',
    'Waiting for a visible joystick', 'Mob stop:', 'Returning DG Goal',
    'Top confirmed;', 'Rechecking the previous skull', 'Row is moving;',
    'Scroll jumped', 'Still locating the top', 'Joystick input not sent:',
)


def progress_message(message):
    if message.startswith(DIAGNOSTIC_PREFIXES):return False
    if re.match(r'Boss \d+(?: avoidance summary:|: (?:dodge|watch) avoidance)',message):return False
    return True


class LogView:
    def __init__(self):
        self.progress=deque(maxlen=500)
        self.details=deque(maxlen=3000)

    def append(self,message,line,important=False):
        self.details.append(line)
        visible=important or progress_message(message)
        if visible:self.progress.append(line)
        return visible

    def clear(self):
        self.progress.clear();self.details.clear()
