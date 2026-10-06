import unittest
from legion.warning_catalog import candidates,definitions


class WarningCatalogTests(unittest.TestCase):
    def test_internal_number_is_not_visible_roster_order(self):
        rows=candidates({'name':'Snakebog (Hero)'},{'id':'S_Bs2002004'})
        self.assertTrue(rows);self.assertTrue(all('Boss 4' in r['name'] for r in rows))
        self.assertTrue(all(r['shape']=='circle' for r in rows))

    def test_thalion_and_korsen_have_sector_candidates(self):
        for ident in ('Bs2002002','Bs2002007'):
            self.assertIn('sector',[r['shape'] for r in candidates({'name':'Snakebog'},{'id':ident})])

    def test_missing_assignment_is_empty_not_guessed(self):
        self.assertEqual(candidates({'name':'Unknown dungeon'},{'id':'Bs2002004'}),[])
        self.assertEqual(candidates({'name':'Snakebog'},{'id':'Unresolved'}),[])

    def test_definitions_have_positive_casts_and_supported_shapes(self):
        self.assertGreater(len(definitions()),100)
        for r in definitions():
            self.assertGreater(r['cast_ms'],0)
            self.assertIn(r['shape'],('sector','circle','rectangle','multiple circles','semicircle'))
