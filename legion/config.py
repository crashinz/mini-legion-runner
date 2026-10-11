from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import copy

SNAKEBOG_IDS = {'f1002', 'S_f1002'}

STEPS = ["Red reward chest", "Open all", "Confirm rewards", "Again (top)",
         "Challenge again", "Confirm clear reward", "Confirm party reminder", "Start dungeon", "Ready"]


def assets():
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent)) / "assets"


def data_dir():
    result = Path(os.environ.get("MINILEGION_DATA", str(Path(os.environ.get("APPDATA", str(Path.home()))) / "MiniLegionRunner")))
    result.mkdir(parents=True, exist_ok=True)
    return result


def defaults():
    return {"adb": "", "serial": "", "activity":"Dungeons", "fishing_runs":1,"fishing_bait":False,"fishing_lead_ms":25, "quest_runs":1, "quest_retry":90,"quest_teleport":True,
            "stop_mode":"Off", "stop_minutes":60, "stop_clock":"23:00", "stop_behavior":"Finish current",
            "bosses": 4, "runs": 1, "mode": "Visual skull detection",
            "waits": [[90, 120] for _ in range(4)], "max_wait": 600, "panel": [12/900, 908/1600, 416/900, 1149/1600],
            "threshold": .84, "restart": [], "screen_ratio": None, "scroll_limit": 16,
            "step_delay": 2.5, "load_wait": 12, "calibrated": False, "roster": [], "portrait_threshold": .88,
            "avoidance_mode": "Off", "avoidance_anchor": [.5,.53], "avoidance_party_radius":140,
            "avoidance_input": "Joystick drag", "clear_mobs":False,
            "clear_mobs_distance":12, "solo_loot_tickets":False}


def load():
    config = defaults()
    path = data_dir() / "settings.json"
    if path.exists():
        config.update(json.loads(path.read_text(encoding="utf-8")))
    elif (assets()/'snakebog.json').exists():
        config.update(json.loads((assets()/'snakebog.json').read_text(encoding='utf-8')))
    # Versions 0.1.0/0.1.1 cleared the portraits when the plain Snakebog entry
    # was selected. Repair that saved selection without resetting run options.
    if config.get('catalog_id') in SNAKEBOG_IDS and not config.get('roster'):
        apply_catalog_roster(config, {'id': config['catalog_id'],
                                     'name': 'Snakebog' if config['catalog_id']=='f1002' else 'Snakebog (Hero)'})
        save(config)
    if not config.get('selection_mode'):
        config['selection_mode']='skull_order'
        shared_setup(config)
        save(config)
    if not config.get('iron_arm_clearing_added'):
        # User-selected clearing, minimap (156,28), before the bridge to Ed Van.
        # Only seed missing settings; disabled or edited positions stay untouched.
        rows=config.setdefault('boss_positions',{}).setdefault('f1003',{})
        rows.setdefault('3',dict(enabled=True,fight=[9390,1710],escape=[9030,1830],
                                 source='Iron Arm clearing'))
        config['iron_arm_clearing_added']=True
        save(config)
    if not config.get('dim_mob_stops_added'):
        rows=config.setdefault('mob_stops',{}).setdefault('f1003',{})
        for i,point in enumerate(([52,59],[47,26],[102,22],[158,28],[145,51],None,None)):
            rows.setdefault(str(i),point)
        config['dim_mob_stops_added']=True
        save(config)
    if not config.get('snake_korsen_direct_added'):
        # The recorded Vexis-to-Korsen approach has no intervening pack.
        # Preserve any explicitly saved stop, including a custom coordinate.
        config.setdefault('mob_stops',{}).setdefault('f1002',{}).setdefault('6',None)
        config['snake_korsen_direct_added']=True
        save(config)
    if not config.get('snake_vexis_stop_added'):
        # Recorded approach: the bridge stop (102,18) precedes the pack.
        # The walkable bend at (97,26) reaches it before Vexis at (107,29).
        config.setdefault('mob_stops',{}).setdefault('f1002',{}).setdefault('5',[97,26])
        config['snake_vexis_stop_added']=True
        save(config)
    if not config.get('moonclaw_mob_stops_added'):
        # User-selected minimap stops; Normal and Hero share the same map.
        # Keep saved coordinates and explicit skips, and leave clearing opt-in.
        rows=config.setdefault('mob_stops',{}).setdefault('f1004',{})
        for i,point in enumerate(([61,51],None,None,None,[106,58],None,None)):
            rows.setdefault(str(i),point)
        config['moonclaw_mob_stops_added']=True
        save(config)
    return config


def shared_setup(config):
    preset=json.loads((assets()/'snakebog.json').read_text(encoding='utf-8'))
    for key in ('panel','screen_ratio','panel_header_template','panel_header_box'):
        if not config.get('calibrated') or key not in config:
            config[key]=copy.deepcopy(preset[key])
    if len(config.get('restart', [])) != len(STEPS):
        config['restart']=copy.deepcopy(preset['restart'])
    config['calibrated']=True
    config.pop('dungeon_template',None)


def apply_catalog_roster(config, dungeon):
    """Select catalog metadata and attach known image samples when available."""
    if dungeon['id'] in SNAKEBOG_IDS:
        preset=json.loads((assets()/'snakebog.json').read_text(encoding='utf-8'))
        names=preset['boss_names']
        existing_names=config.get('boss_names', [])
        same_order=existing_names==names
        # Keep custom samples and timing choices for this same known roster.
        preserve={}
        if same_order and len(config.get('waits', []))==8:
            preserve['waits']=copy.deepcopy(config['waits'])
        if same_order and config.get('catalog_id') in SNAKEBOG_IDS and len(config.get('roster', []))==8:
            for key in ('roster','panel','screen_ratio'):
                if key in config: preserve[key]=copy.deepcopy(config[key])
        if len(config.get('restart', []))==len(STEPS) and config.get('catalog_id') in SNAKEBOG_IDS:
            preserve['restart']=copy.deepcopy(config['restart'])
        # The user's timing mode is independent of selecting a dungeon.
        if 'mode' in config: preserve['mode']=config['mode']
        config.update(preset)
        config.update(preserve)
        config.update(profile='Snakebog (Normal / Hero) — configured',catalog_id=dungeon['id'],
                      dungeon_template='snakebog/dungeon-family.png')
        config['selection_mode']='skull_order'
        shared_setup(config)
        return True
    names=[boss['name'] for boss in dungeon['bosses']]
    keep=config.get('catalog_id')==dungeon['id'] and config.get('boss_names')==names
    config.update(profile=dungeon['name'],catalog_id=dungeon['id'],boss_names=names,bosses=len(names))
    if not keep:
        config.update(roster=[],waits=[[90,120] for _ in names])
        config.pop('dungeon_template',None)
        config.pop('panel_header_template',None)
    config['selection_mode']='skull_order'
    shared_setup(config)
    return bool(names)


def save(config):
    path = data_dir() / "settings.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(config, indent=2), encoding="utf-8")
    temp.replace(path)


def template_path(name):
    custom = data_dir() / f"{name}.png"
    return custom if custom.exists() else assets() / f"{name}.png"


def resolve_template(filename):
    local = data_dir()/filename
    return local if local.exists() else assets()/filename
