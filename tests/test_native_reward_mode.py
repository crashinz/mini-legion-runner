"""The rc55 runtime pixels that were missed by the calibrated-video template."""
import copy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw, ImageEnhance

from legion.dungeon_mode import detect_dungeon_mode, shared_reward_evidence
from legion.engine import Runner
from test_runner import Device, FastControl, config


FIXTURES=Path(__file__).parent/'fixtures'/'dungeon-mode'


def native_frame(boss=1, suffix=True, chest=True):
    image=Image.new('RGB',(780,1387),(85,95,90))
    with Image.open(FIXTURES/f'moonclaw-native-boss-{boss}-label.png') as crop:
        image.paste(crop,(550,315))
    if chest:
        with Image.open(FIXTURES/f'moonclaw-native-boss-{boss}-shared-hud.png') as crop:
            image.paste(crop,(12,570))
    if not suffix:
        ImageDraw.Draw(image).rectangle((665,333,725,362),fill=(170,139,108))
    return image


def runner(frames,selected='f1004'):
    cfg=config();cfg.update(catalog_id=selected,bosses=2,runs=1,clear_mobs=False)
    device=Device(frames);result=Runner(device,cfg,FastControl())
    capture=result.screen
    def source_screen():
        image=capture();result.capture_started=device.index*.2
        return image
    result.screen=source_screen
    result.begin_ordered_list=Mock();result.start_encounter=Mock(return_value=object())
    result.wait_for_boss=Mock();result.collect_solo_chest=Mock();result.restart_step=Mock()
    return result,device


class NativeRewardModeTests(unittest.TestCase):
    def test_actual_native_labels_and_independent_shared_artwork(self):
        for boss in (1,3,7):
            with self.subTest(boss=boss):
                image=native_frame(boss)
                self.assertEqual(detect_dungeon_mode(image),('f1004','hero'))
                self.assertEqual(shared_reward_evidence(image).family,'f1004')

    def test_covered_suffix_keeps_mode_unknown_but_shared_affordance_visible(self):
        for boss in (1,3,7):
            image=native_frame(boss,suffix=False)
            self.assertIsNone(detect_dungeon_mode(image))
            self.assertEqual(shared_reward_evidence(image).family,'f1004')
        self.assertIsNone(shared_reward_evidence(native_frame(suffix=False,chest=False)))

    def test_shared_chest_without_visible_moonclaw_name_is_unknown(self):
        image=native_frame(suffix=False)
        ImageDraw.Draw(image).rectangle((578,333,664,362),fill=(170,139,108))
        self.assertIsNone(shared_reward_evidence(image))
        with Image.open(FIXTURES/'labregan-normal.png') as other:
            image.paste(other,(550,315))
        self.assertIsNone(shared_reward_evidence(image))

    def test_recorded_modal_and_dimmed_artwork_cannot_resolve_rewards(self):
        image=Image.new('RGB',(780,1387),(85,95,90))
        for part,point in [('label',(550,315)),('shared-hud',(12,570))]:
            with Image.open(FIXTURES/f'moonclaw-modal-133103-{part}.png') as crop:
                image.paste(crop,point)
        self.assertIsNone(detect_dungeon_mode(image))
        self.assertIsNone(shared_reward_evidence(image))
        self.assertIsNone(shared_reward_evidence(ImageEnhance.Brightness(native_frame()).enhance(.72)))

    def test_moved_or_covered_chest_is_not_a_fixed_hud_affordance(self):
        image=native_frame(chest=False,suffix=False)
        with Image.open(FIXTURES/'moonclaw-native-boss-1-shared-hud.png') as crop:
            image.paste(crop,(280,590))
        self.assertIsNone(shared_reward_evidence(image))
        image=native_frame(suffix=False)
        ImageDraw.Draw(image).rectangle((30,645,82,683),fill=(120,110,100))
        self.assertIsNone(shared_reward_evidence(image))

    def test_native_hero_cycle_leaves_per_boss_loot_and_claims_shared_at_end(self):
        instance,device=runner([native_frame(1),native_frame(3)])
        saved=copy.deepcopy(instance.cfg)
        instance.run()
        instance.collect_solo_chest.assert_not_called()
        self.assertEqual(instance.wait_for_boss.call_count,2)
        self.assertEqual([c.args[0] for c in instance.restart_step.call_args_list],[0,1,2])
        self.assertEqual(instance.cfg,saved)
        self.assertFalse(device.taps or device.swipes)

    def test_unreadable_suffix_cycle_uses_shared_evidence_without_claiming_hero(self):
        instance,_=runner([native_frame(1,suffix=False),native_frame(3,suffix=False)])
        instance.run()
        self.assertTrue(instance.reward_mode_confirmed)
        self.assertEqual(instance.reward_policy,'shared')
        self.assertEqual(instance.reward_catalog_id,'f1004')  # No inferred map mode.
        instance.collect_solo_chest.assert_not_called()
        self.assertEqual(instance.restart_step.call_count,3)

    def test_real_normal_label_without_shared_chest_preserves_per_boss_collection(self):
        image=Image.new('RGB',(780,1387),(85,95,90))
        with Image.open(FIXTURES/'moonclaw-normal-005.png') as crop:image.paste(crop,(550,315))
        self.assertIsNone(shared_reward_evidence(image))
        instance,_=runner([image,image],'S_f1004')
        instance.run()
        self.assertEqual([c.args[0] for c in instance.collect_solo_chest.call_args_list],[0,1])
        instance.restart_step.assert_not_called()

    def test_same_source_or_reused_frame_cannot_supply_two_observations(self):
        for same_image in (False,True):
            with self.subTest(same_image=same_image):
                instance,_=runner([]);image=native_frame();counter=[0]
                def screen():
                    counter[0]+=1
                    instance.capture_started=counter[0] if same_image else 10.
                    return image if same_image else image.copy()
                instance.screen=screen
                self.assertTrue(instance.solo_rewards(verify=True))
                self.assertFalse(getattr(instance,'reward_mode_confirmed',False))

    def test_pause_between_observations_requires_a_new_pair(self):
        instance,device=runner([native_frame()])
        waits=[0]
        def wait(seconds):
            waits[0]+=1
            instance.control.paused.set();instance.control.paused.clear()
        instance.control.wait=wait
        self.assertTrue(instance.solo_rewards(verify=True))
        self.assertFalse(getattr(instance,'reward_mode_confirmed',False))
        self.assertEqual(device.index,3)


if __name__=='__main__':unittest.main()
