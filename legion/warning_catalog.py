"""Read-only configuration candidates; never a claim of tested warning coverage."""
import json
import re
from functools import lru_cache
from .config import assets


@lru_cache(maxsize=1)
def definitions():
    return json.loads((assets()/'warning-skills.json').read_text(encoding='utf8'))['skills']


def candidates(dungeon,boss):
    # Internal boss IDs stay stable when DG Goal orders them differently.
    match=re.fullmatch(r'(?:S_)?Bs\d+(\d{3})',boss['id'])
    if not match:return []
    number=int(match.group(1))
    family=re.sub(r'\s*\([^)]*\)','',dungeon['name'])
    compact=lambda value:re.sub(r'[^a-z0-9]','',value.lower())
    family=compact(family)
    result=[]
    for skill in definitions():
        label=skill['name']
        numbered=re.search(r'Boss\s+(\d+)\b',label,re.I)
        if numbered and int(numbered.group(1))==number and family in compact(label):result.append(skill)
    return result
