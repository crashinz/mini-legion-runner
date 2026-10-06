import json
from pathlib import Path
import unittest
from PIL import Image,ImageDraw
from legion.health import read_health,CharacterHealth


class HealthTests(unittest.TestCase):
    def test_manually_checked_real_hud_values_reject_ambiguous_frames(self):
        root=Path(__file__).parent/'fixtures'
        samples=json.loads((root/'health-percentages.json').read_text())
        sheet=Image.open(root/'health-percentages.png')
        for i,row in enumerate(samples):
            image=Image.new('RGB',(780,1387))
            image.paste(sheet.crop((0,i*22,68,i*22+22)),(40,1158))
            with self.subTest(i=i,value=row['value']):
                value=read_health(image)
                if row['readable']:self.assertEqual(value,row['value'])
                else:self.assertIn(value,(None,row['value']))

    def test_missing_or_covered_health_is_unknown_and_does_not_read_boss_hp(self):
        image=Image.new('RGB',(780,1387))
        ImageDraw.Draw(image).text((200,175),'80%',fill='yellow')
        self.assertIsNone(read_health(image))
        ImageDraw.Draw(image).rectangle((40,1158,108,1180),fill='yellow')
        self.assertIsNone(read_health(image))
        self.assertIsNone(read_health(image.resize((900,1600))))

    def stable(self,health,value,t,warning=False):
        health.observe(value,t,warning)
        health.observe(value,t+.1,warning)

    def test_warning_keeps_lowest_health_even_after_healing(self):
        health=CharacterHealth();self.stable(health,100,0)
        self.stable(health,100,.2,True)
        self.stable(health,80,.5);self.stable(health,100,.8)
        health.observe(100,4)
        events=health.drain()
        self.assertTrue(any('100% -> 80%' in e for e in events))
        self.assertTrue(any('before 100%, minimum 80%, last 100%' in e for e in events))
        self.assertTrue(all('Other party members unverified' in e or 'other party members unverified' in e for e in events))

    def test_no_drop_is_never_reported_as_success(self):
        health=CharacterHealth();self.stable(health,100,0)
        self.stable(health,100,.2,True);health.finish()
        event=health.drain()[0]
        self.assertIn('no drop observed',event)
        self.assertIn('conceal damage',event)

    def test_missed_warning_and_single_frame_ocr_error(self):
        health=CharacterHealth();self.stable(health,100,0)
        health.observe(20,.2);health.observe(100,.3)
        self.assertEqual(health.drain(),[])
        self.stable(health,75,.4)
        self.assertIn('without a matched warning',health.drain()[0])

    def test_unreadable_before_and_after_are_unknown(self):
        for readable_before in (True,False):
            health=CharacterHealth()
            if readable_before:self.stable(health,100,0)
            health.observe(None,3,True);health.finish()
            self.assertIn('outcome unknown',health.drain()[0])

    def test_long_gap_does_not_turn_old_health_into_a_new_drop(self):
        health=CharacterHealth();self.stable(health,100,0)
        self.stable(health,30,5)
        self.assertEqual(health.drain(),[])
