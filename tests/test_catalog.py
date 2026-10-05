import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from legion.config import assets, defaults, load, apply_catalog_roster, resolve_template
from legion.engine import Runner, Control
from PIL import Image


class CatalogTests(unittest.TestCase):
    def setUp(self):
        data=json.loads((assets()/'dungeons.json').read_text(encoding='utf8'))
        self.catalog={d['id']:d for d in data['dungeons']}

    def test_both_snakebog_entries_use_identical_game_portrait_ids(self):
        first=self.catalog['f1002']['bosses']; second=self.catalog['S_f1002']['bosses']
        self.assertEqual([(b['name'],b['head']) for b in first],[(b['name'],b['head']) for b in second])

    def test_both_selections_are_ready_without_teaching(self):
        for identity in ['f1002','S_f1002']:
            with self.subTest(identity=identity):
                cfg=defaults()
                self.assertTrue(apply_catalog_roster(cfg,self.catalog[identity]))
                self.assertEqual(cfg['bosses'],8); self.assertEqual(len(cfg['roster']),8)
                self.assertEqual(len(cfg['restart']),9)
                for row in cfg['roster']: self.assertTrue(resolve_template(row['template']).exists())
                runner=Runner(None,cfg,Control())
                im=Image.open(Path(__file__).parent/'fixtures'/'native-top.png')
                runner.ensure_dungeon_screen(im)
                self.assertIn(0,runner.visible(im))

    def test_variant_switch_preserves_custom_waits_and_samples(self):
        cfg=defaults(); apply_catalog_roster(cfg,self.catalog['S_f1002'])
        cfg.update(waits=[[11,29] for _ in range(8)],mode='Per-boss timers',runs=14)
        cfg['roster'][0]['custom_test_marker']=True
        cfg['restart'][0]['delay']=4
        original=copy.deepcopy(cfg)
        apply_catalog_roster(cfg,self.catalog['f1002'])
        for key in ('waits','mode','runs','roster','restart'):
            self.assertEqual(cfg[key],original[key])

    def test_legacy_empty_saved_snakebog_is_repaired(self):
        cfg=defaults()
        cfg.update(catalog_id='f1002',profile='Snakebog',bosses=8,roster=[],
                   boss_names=[b['name'] for b in self.catalog['f1002']['bosses']],
                   waits=[[33,57] for _ in range(8)],mode='Per-boss timers',runs=7,
                   adb='saved-adb-path',serial='saved-device')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            (path/'settings.json').write_text(json.dumps(cfg),encoding='utf8')
            with patch('legion.config.data_dir',return_value=path):
                repaired=load()
                self.assertEqual(len(repaired['roster']),8)
                for key in ('waits','mode','runs','adb','serial'):
                    self.assertEqual(repaired[key],cfg[key])
                saved=json.loads((path/'settings.json').read_text(encoding='utf8'))
                self.assertEqual(len(saved['roster']),8)

    def test_unrelated_dungeon_does_not_inherit_snakebog_portraits(self):
        cfg=defaults(); apply_catalog_roster(cfg,self.catalog['S_f1002'])
        self.assertTrue(apply_catalog_roster(cfg,self.catalog['f1001']))
        self.assertEqual(cfg['roster'],[])
        self.assertNotIn('dungeon_template',cfg)
        self.assertEqual(cfg['selection_mode'],'skull_order')
        self.assertEqual(len(cfg['restart']),9)

    def test_every_nonempty_catalog_entry_has_shared_setup(self):
        for dungeon in self.catalog.values():
            cfg=defaults()
            self.assertEqual(apply_catalog_roster(cfg,dungeon),bool(dungeon['bosses']))
            self.assertEqual(cfg['bosses'],len(dungeon['bosses']))
            self.assertEqual(cfg['selection_mode'],'skull_order')
            self.assertEqual(len(cfg['restart']),9)
            self.assertTrue(cfg['panel_header_template'])

    def test_reselecting_custom_roster_keeps_saved_portraits(self):
        cfg=defaults(); dungeon=self.catalog['f1001']
        apply_catalog_roster(cfg,dungeon)
        cfg['roster']=[{'template':'custom'} for _ in dungeon['bosses']]
        self.assertTrue(apply_catalog_roster(cfg,dungeon))
        self.assertEqual(len(cfg['roster']),len(dungeon['bosses']))


if __name__=='__main__': unittest.main()
