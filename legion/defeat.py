"""Recognize the defeat dialog and its free, safe-location revival only."""
from functools import lru_cache
from PIL import Image
from .config import assets
from .vision import matches


@lru_cache(maxsize=3)
def template(name):
    return Image.open(assets()/'defeat'/f'{name}.png').convert('RGB')


def defeat_screen(image):
    return bool(matches(image,template('title'),(.30,.32,.70,.42),.92,scales=(.98,1,1.02)))


def safe_revive(image):
    if not defeat_screen(image):return None
    if not matches(image,template('safe-label'),(.20,.58,.47,.65),.92,scales=(.98,1,1.02)):return None
    # The right-hand instant revival consumes an item. Only the orange,
    # enabled left button, beneath the Safe Revive label, is eligible.
    found=matches(image,template('safe-ready'),(.22,.62,.44,.68),.94,scales=(.98,1,1.02))
    return max(found,key=lambda h:h.score) if found else None
