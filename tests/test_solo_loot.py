import unittest
from pathlib import Path
from unittest.mock import Mock,patch
from PIL import Image,ImageDraw
from legion.solo_loot import reward_action,world_chest,solo_dungeon,unavailable_close,ticket_open
from legion.vision import matches
from legion.config import assets
from legion.engine import Runner,RunError

ROOT=Path(__file__).parent/'fixtures'
PANEL=(.01,.57,.46,.73)


class SoloLootTests(unittest.TestCase):
    def test_retry_uses_another_visible_patch_of_same_chest(self):
        image=Image.open(ROOT/'sareal-chest-lid-outside-hitbox.png')
        lid=world_chest(image,None,0,0)
        side=world_chest(image,None,0,1)
        self.assertTrue(350<lid.x<370 and 720<lid.y<745)
        self.assertTrue(335<side.x<365 and 745<side.y<780)
        self.assertGreater(side.y-lid.y,15)
        self.assertEqual(world_chest(image,None,0,2),lid)
        self.assertIsNone(world_chest(image,None,1,1))
        covered=image.copy()
        ImageDraw.Draw(covered).rectangle((325,740,377,785),fill=(90,95,90))
        remaining=world_chest(covered,None,0,1)
        self.assertTrue(remaining is None or remaining.y<745)

    def test_unresponsive_chest_retries_patch_then_confirms_reward(self):
        runner=self.loot_runner()
        runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,
            chest_clicked_at=-float('inf'))}
        frames=iter([(10,'chest'),(11,'chest'),(17,'chest'),(18,'chest'),
                     (19,'reward'),(20,'reward'),(21,'world')])
        now=[0.]
        def screen():now[0],im=next(frames);return im
        runner.screen=screen
        reward=Mock(x=390,y=900)
        def chest(im,panel,index,attempt):
            self.assertEqual(index,0)
            return Mock(x=350+attempt*20,y=760) if im=='chest' else None
        with patch('legion.solo_loot.reward_action',side_effect=lambda im:('confirm',reward) if im=='reward' else (None,None)), \
             patch('legion.solo_loot.world_chest',side_effect=chest), \
             patch('legion.engine.panel_control',side_effect=lambda im,p,k:reward if k=='expand' else None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.time.monotonic',side_effect=lambda:now[0]):
            runner.collect_solo_chest(0,drain=False)
        self.assertEqual([call.args for call in runner.tap.call_args_list],[(350,760),(370,760),(390,900)])
        self.assertTrue(runner.solo_loot_progress[0]['confirmed'])
        self.assertEqual(runner.solo_loot_progress[0]['chest_attempt'],0)

    def test_translucent_dim_chest_front_is_recognized_without_clicking_machine(self):
        image=Image.open(ROOT/'dim-faded-chest.png')
        hit=world_chest(image,None,0)
        self.assertIsNotNone(hit);self.assertTrue(445<hit.x<558 and 690<hit.y<783)
        self.assertIsNone(world_chest(image,(.01,.50,.75,.74),0))
        self.assertIsNone(world_chest(Image.open(ROOT/'dim-machine-empty.png'),None,0))

    def test_eldrin_chest_at_camera_edge_is_found_above_normal_combat_region(self):
        image=Image.open(ROOT/'eldrin-chest-upper-screen.png')
        hit=world_chest(image,None,0)
        self.assertIsNotNone(hit)
        self.assertTrue(400<=hit.x<=500 and 195<=hit.y<=280)
        self.assertIsNone(world_chest(image,(.35,.14,.68,.27),0))
        covered=image.copy();ImageDraw.Draw(covered).rectangle((365,170,510,290),fill=(90,95,90))
        self.assertIsNone(world_chest(covered,None,0))
        # The same art inside the minimap must not authorize a click.
        hud=Image.new('RGB',image.size,(90,95,90))
        hud.paste(image.crop((375,170,510,290)),(540,170))
        self.assertIsNone(world_chest(hud,None,0))

    def test_vorgath_chest_lock_remains_visible_below_party_health_bar(self):
        image=Image.open(ROOT/'vorgath-chest-behind-health.png')
        hit=world_chest(image,None)
        self.assertIsNotNone(hit)
        self.assertTrue(418<=hit.x<=460 and 574<=hit.y<=614)
        covered=image.copy();ImageDraw.Draw(covered).rectangle((415,570,464,618),fill=(90,95,90))
        self.assertIsNone(world_chest(covered,None))
        self.assertIsNone(world_chest(image,(.40,.38,.65,.48)))

    def test_missing_chest_returns_to_fight_then_collects_visible_loot(self):
        runner=self.loot_runner();runner.native_size=(900,1600);runner.adb=Mock();runner.capture_started=100
        frames=iter([(0,'empty'),(3,'empty'),(3.1,'fresh'),(4,'chest'),(5.1,'chest'),(6,'reward'),(7.2,'reward'),(8,'world')])
        now=[0.]
        def screen(**kwargs):
            now[0],im=next(frames);runner.capture_started=now[0];return im
        runner.screen=screen
        runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,chest_clicked_at=-float('inf'))}
        hit=Mock(x=390,y=770)
        search=Mock();search.gesture.return_value=(390,967,330,1000,450)
        with patch('legion.solo_loot.reward_action',side_effect=lambda im:('confirm',hit) if im=='reward' else (None,None)), \
             patch('legion.solo_loot.world_chest',side_effect=lambda im,*a:hit if im=='chest' else None), \
             patch('legion.engine.panel_control',side_effect=lambda im,p,k:hit if k=='expand' else None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.navigator_for_config'),patch('legion.loot_search.LootSearch',return_value=search), \
             patch('legion.engine.time.monotonic',side_effect=lambda:now[0]):
            runner.collect_solo_chest(0,drain=False)
        runner.adb.swipe.assert_called_once()
        self.assertEqual(runner.tap.call_count,2)
        self.assertTrue(runner.solo_loot_progress[0]['confirmed'])

    def test_one_ticket_chest_requires_icon_cost_and_affordable_balance(self):
        image=Image.open(ROOT/'solo-loot-ticket.png')
        self.assertEqual(reward_action(image),('not-free',None))
        self.assertIsNotNone(ticket_open(image))
        for box in ((336,886,371,923),(420,888,451,916),(376,888,420,916),(300,380,470,425)):
            covered=image.copy();ImageDraw.Draw(covered).rectangle(box,fill=(223,205,181))
            self.assertIsNone(ticket_open(covered))
        # A second cost digit must not be accepted as a single ticket.
        higher=image.copy();ImageDraw.Draw(higher).rectangle((454,893,463,910),fill='black')
        self.assertIsNone(ticket_open(higher))
        # A red insufficient balance cannot authorize opening.
        import numpy as np
        arr=np.array(image);part=arr[888:916,376:420];r,g,b=part.transpose(2,0,1).astype(int)
        green=(g>150)&(g-r>60)&(g-b>60);part[green]=[255,40,40]
        self.assertIsNone(ticket_open(Image.fromarray(arr)))
        for stamp in (108,181,185):
            self.assertIsNone(ticket_open(Image.open(ROOT/f'solo-loot-{stamp}.png')))

    def test_ticket_permission_opens_then_confirms_without_reopening(self):
        runner=self.loot_runner();runner.cfg['solo_loot_tickets']=True
        runner.screen=Mock(side_effect=['ticket']*6+['animation']*2+['reward']*2+['world'])
        runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,chest_clicked_at=0)}
        hit=Mock(x=390,y=960)
        with patch('legion.solo_loot.reward_action',side_effect=lambda im:('not-free',None) if im=='ticket' else ('confirm',hit) if im=='reward' else (None,None)), \
             patch('legion.solo_loot.ticket_open',return_value=hit), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.time.monotonic',side_effect=range(100,200)):
            runner.collect_solo_chest(0,drain=False)
        self.assertEqual(runner.tap.call_count,2)
        self.assertTrue(runner.solo_loot_progress[0]['confirmed'])

    def test_disallowed_chest_is_skipped_without_endless_retry(self):
        runner=self.loot_runner()
        runner.screen=Mock(side_effect=['paid']*2+['empty']*10)
        runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,chest_clicked_at=0,inspecting=True)}
        hit=Mock(x=697,y=360)
        with patch('legion.solo_loot.reward_action',side_effect=lambda im:('not-free',None) if im=='paid' else (None,None)), \
             patch('legion.solo_loot.unavailable_close',return_value=hit), \
             patch('legion.solo_loot.ticket_open') as ticket, \
             patch('legion.solo_loot.world_chest',return_value=None), \
             patch('legion.engine.panel_control',side_effect=lambda im,p,k:hit if k=='expand' else None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.time.monotonic',side_effect=range(100,200)):
            runner.collect_solo_chest(0)
        ticket.assert_not_called();self.assertEqual(runner.tap.call_count,1)
        self.assertFalse(runner.solo_loot_progress[0]['confirmed'])
        self.assertIn('loot skipped',runner.log.call_args.args[0])

    def test_live_two_chests_can_be_inspected_nearest_first(self):
        image=Image.open(ROOT/'snakebog-two-chests.png')
        self.assertIsNone(world_chest(image,None))
        first=world_chest(image,None,0);second=world_chest(image,None,1)
        self.assertTrue(640<first.y<740)
        self.assertTrue(510<second.y<600)
        self.assertIsNone(world_chest(image,None,2))

    def test_unavailable_chest_close_requires_title_and_visible_cross(self):
        image=Image.open(ROOT/'solo-loot-108.png').copy()
        self.assertIsNone(unavailable_close(image))
        ImageDraw.Draw(image).rectangle((315,885,465,925),fill=(223,205,181))
        self.assertIsNotNone(unavailable_close(image))
        ImageDraw.Draw(image).rectangle((670,330,725,390),fill='black')
        self.assertIsNone(unavailable_close(image))

    def test_collects_two_rewards_before_continuing_and_waits_through_animation(self):
        runner=self.loot_runner()
        runner.screen=Mock(side_effect=['first']*2+['open']*2+['animation']*2+['reward']*2+
            ['second']*2+['open']*2+['reward']*2+['empty']*10)
        runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,chest_clicked_at=-float('inf'))}
        hits={name:Mock(x=x,y=600) for name,x in [('first',10),('second',20),('open',30),('reward',50)]}
        def reward(im):return {'open':('open',hits['open']),'reward':('confirm',hits['reward'])}.get(im,(None,None))
        def chest(im,*args):
            self.assertNotEqual(im,'animation')
            return hits.get(im)
        with patch('legion.solo_loot.reward_action',side_effect=reward), \
             patch('legion.solo_loot.world_chest',side_effect=chest), \
             patch('legion.engine.panel_control',side_effect=lambda im,p,k:Mock() if k=='expand' else None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.time.monotonic',side_effect=range(100,300)):
            runner.collect_solo_chest(0)
        self.assertEqual([c.args[0] for c in runner.tap.call_args_list],[10,30,50,20,30,50])
        runner.restore_boss_panel.assert_called_once()

    def test_paid_chest_is_closed_then_next_free_chest_is_collected(self):
        runner=self.loot_runner()
        runner.screen=Mock(side_effect=['world']*2+['paid']*2+['world']*2+['free']*2+['reward']*2+['empty']*10)
        runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,chest_clicked_at=-float('inf'))}
        hit=lambda x:Mock(x=x,y=600)
        def reward(im):return {'paid':('not-free',None),'free':('open',hit(30)),'reward':('confirm',hit(50))}.get(im,(None,None))
        with patch('legion.solo_loot.reward_action',side_effect=reward), \
             patch('legion.solo_loot.unavailable_close',return_value=hit(90)), \
             patch('legion.solo_loot.world_chest',side_effect=lambda im,p,i,attempt=0:hit(10+10*i) if im=='world' else None), \
             patch('legion.engine.panel_control',side_effect=lambda im,p,k:Mock() if k=='expand' else None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.time.monotonic',side_effect=range(100,300)):
            runner.collect_solo_chest(0)
        self.assertEqual([c.args[0] for c in runner.tap.call_args_list],[10,90,20,30,50])

    def test_snakebog_chest_front_below_overlapping_health_bar(self):
        image=Image.open(ROOT/'snakebog-chest-health-overlap.png')
        hit=world_chest(image,None)
        self.assertIsNotNone(hit)
        self.assertTrue(321<hit.x<430 and 576<hit.y<608)
        # Keep the overlapping health bar and lid: these alone must not
        # authorize tapping the player or an unrelated world object.
        ImageDraw.Draw(image).rectangle((315,575,445,612),fill='black')
        self.assertIsNone(world_chest(image,None))

    def test_two_snakebog_chests_are_not_chosen_arbitrarily(self):
        image=Image.open(ROOT/'snakebog-chest-health-overlap.png')
        image.paste(image.crop((315,508,445,612)),(140,750))
        self.assertIsNone(world_chest(image,None))

    def test_ragmar_chest_behind_warrior_uses_exposed_left_lid(self):
        image=Image.open(ROOT/'ragmar-chest-behind-warrior.png')
        hit=world_chest(image,None)
        self.assertIsNotNone(hit)
        self.assertTrue(330<hit.x<365 and 626<hit.y<666)
        ImageDraw.Draw(image).rectangle((320,615,470,743),fill='black')
        self.assertIsNone(world_chest(image,None))

    def test_daily_vip_free_label_authorizes_only_the_complete_phrase(self):
        image=Image.open(ROOT/'solo-loot-vip-free.png')
        action,hit=reward_action(image)
        self.assertEqual(action,'open')
        self.assertTrue(370<hit.x<410 and 930<hit.y<980)
        # Neither a VIP promotion without Free nor Free by itself is enough.
        for box in ((500,887,553,920),(229,887,500,920),(229,887,553,920)):
            covered=image.copy();ImageDraw.Draw(covered).rectangle(box,fill=(223,205,181))
            self.assertEqual(reward_action(covered),('not-free',None))

    def test_chest_behind_warrior_uses_exposed_gold_right_lid(self):
        image=Image.open(ROOT/'zarcal-chest-behind-warrior.png')
        hit=world_chest(image,None)
        self.assertIsNotNone(hit)
        self.assertTrue(431<hit.x<470 and 613<hit.y<658)
        ImageDraw.Draw(image).rectangle((425,604,478,735),fill='black')
        self.assertIsNone(world_chest(image,None))

    def test_mana_shard_details_on_recorded_rewards_can_be_dismissed(self):
        for stamp in (180,300):
            image=Image.open(ROOT/f'mana-tooltip-{stamp}.png')
            action,hit=reward_action(image)
            self.assertEqual(action,'dismiss-item')
            self.assertTrue(930<hit.y<1000)
        for box in ((155,315,620,510),(280,620,410,710),(280,930,510,1000)):
            image=Image.open(ROOT/'mana-tooltip-180.png').copy()
            ImageDraw.Draw(image).rectangle(box,fill='black')
            self.assertIsNone(reward_action(image)[0])

    def test_new_dungeon_clears_previous_reward_checkpoints(self):
        runner=self.loot_runner()
        runner.cfg.update(runs=2,bosses=1,catalog_id='f1001',restart=[{}])
        runner.skull_order=False;runner.avoidance_mode='Off';runner.control.finish_requested=False
        runner.start_encounter=Mock(return_value=object());runner.wait_for_boss=Mock()
        runner.restart=Mock();runner.recover=lambda fn:fn()
        calls=[]
        def collect(index):
            self.assertEqual(runner.solo_loot_progress,{})
            runner.solo_loot_progress[index]={'confirmed':True};calls.append(index)
        runner.collect_solo_chest=collect
        runner.run()
        self.assertEqual(calls,[0,0])

    def loot_runner(self):
        runner=object.__new__(Runner);runner.cfg={'panel':PANEL}
        runner.control=Mock();runner.emit=Mock();runner.log=Mock();runner.tap=Mock()
        runner.ensure_dungeon_screen=Mock();runner.visible=Mock(return_value={0:None})
        runner.row_status=Mock(return_value=('skull',None));runner.restore_boss_panel=Mock()
        return runner

    def test_confirmed_reward_survives_a_failed_panel_restore(self):
        runner=self.loot_runner();runner.screen=Mock(side_effect=['reward','reward','world','world'])
        runner.restore_boss_panel.side_effect=[RunError('toggle pending'),None]
        hit=Mock(x=390,y=850)
        with patch('legion.solo_loot.reward_action',side_effect=lambda im:('confirm',hit) if im=='reward' else (None,None)), \
             patch('legion.engine.panel_control',return_value=None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.solo_loot.world_chest') as chest:
            with self.assertRaises(RunError):runner.collect_solo_chest(0,drain=False)
            runner.collect_solo_chest(0,drain=False)
        self.assertEqual(runner.tap.call_count,1)
        self.assertEqual(runner.restore_boss_panel.call_count,2)
        chest.assert_not_called()

    def test_tooltip_dismissal_is_followed_by_reward_confirmation(self):
        runner=self.loot_runner();runner.screen=Mock(side_effect=['tooltip','tooltip','reward','reward','world'])
        hit=Mock(x=390,y=970)
        def action(im):return {'tooltip':('dismiss-item',hit),'reward':('confirm',hit)}.get(im,(None,None))
        with patch('legion.solo_loot.reward_action',side_effect=action), \
             patch('legion.engine.panel_control',return_value=None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.engine.time.monotonic',side_effect=range(100,140)):
            runner.collect_solo_chest(0,drain=False)
        self.assertEqual(runner.tap.call_count,2)
        self.assertTrue(runner.solo_loot_progress[0]['confirmed'])

    def test_collecting_animation_does_not_receive_a_second_chest_click(self):
        runner=self.loot_runner()
        runner.solo_loot_progress={0:dict(opened=False,confirmed=False,skull_verified=True,chest_clicked_at=-float('inf'))}
        now=[0.];frames=iter([(0,'world'),(.1,'world'),(.5,'world'),(1.5,'world'),(2.5,'world'),(3,'reward'),(3.2,'reward'),(3.5,'world')])
        def screen():now[0],im=next(frames);return im
        runner.screen=screen;hit=Mock(x=390,y=850)
        with patch('legion.solo_loot.reward_action',side_effect=lambda im:('confirm',hit) if im=='reward' else (None,None)), \
             patch('legion.engine.panel_control',side_effect=lambda im,p,kind:hit if kind=='expand' else None), \
             patch('legion.engine.dungeon_visible',return_value=True), \
             patch('legion.solo_loot.world_chest',return_value=hit), \
             patch('legion.engine.time.monotonic',side_effect=lambda:now[0]):
            runner.collect_solo_chest(0,drain=False)
        self.assertEqual(runner.tap.call_count,2)  # One chest, then Confirm.

    def test_recorded_free_open_and_reward_confirmation(self):
        for stamp,expected in ((102,None),(108,'open'),(181,'confirm'),(185,None)):
            self.assertEqual(reward_action(Image.open(ROOT/f'solo-loot-{stamp}.png'))[0],expected)

    def test_open_button_without_free_label_is_never_authorized(self):
        im=Image.open(ROOT/'solo-loot-108.png').copy()
        ImageDraw.Draw(im).rectangle((315,885,465,925),fill=(223,205,181))
        self.assertEqual(reward_action(im),('not-free',None))

    def test_collectible_world_chest_not_goal_list_preview(self):
        for stamp in (102,409):
            hit=world_chest(Image.open(ROOT/f'solo-loot-{stamp}.png'),PANEL)
            self.assertIsNotNone(hit)
            self.assertLess(hit.y,750)
        for stamp in (108,181,185):
            self.assertIsNone(world_chest(Image.open(ROOT/f'solo-loot-{stamp}.png'),PANEL))

    def test_harrfka_chest_lid_visible_between_party_members(self):
        image=Image.open(ROOT/'harrfka-chest-obscured.png')
        hit=world_chest(image,None)
        self.assertIsNotNone(hit)
        self.assertTrue(350<hit.x<415 and 585<hit.y<630)

    def test_hero_and_unknown_catalogs_keep_shared_reward_flow(self):
        for key in ('f1001','f1002','f1003','f1004','f1005'):
            self.assertTrue(solo_dungeon({'catalog_id':key}))
        for key in ('S_f1003','S_f1004','S_f1005','C_f1004','C_f1005','f1006','','unknown'):
            self.assertFalse(solo_dungeon({'catalog_id':key}))

    def test_moonclaw_and_labregan_collect_each_boss_before_next_encounter(self):
        # Both recorded dungeons expose a Boss chest / Free Open /
        # Confirm sequence between bosses. Dispatch must not skip that flow.
        for key in ('f1004','f1005'):
            with self.subTest(catalog_id=key):
                runner=self.loot_runner()
                runner.cfg.update(runs=1,bosses=2,catalog_id=key,restart=[])
                runner.skull_order=False;runner.avoidance_mode='Off'
                # This orchestration case has no readable minimap label.
                # The explicit catalog remains the fallback in that case.
                runner.screen=Mock(return_value=Image.new('RGB',(780,1387)))
                runner.control.finish_requested=False
                runner.recover=lambda fn:fn()
                events=[]
                def start(index):
                    events.append(('start',index));return object()
                runner.start_encounter=start
                runner.wait_for_boss=lambda index,hit:events.append(('defeat',index))
                runner.collect_solo_chest=lambda index:events.append(('loot',index))
                runner.run()
                self.assertEqual(events,[('start',0),('defeat',0),('loot',0),
                                         ('start',1),('defeat',1),('loot',1)])
                self.assertFalse(runner.cfg.get('solo_loot_tickets',False))

    def test_moonclaw_and_labregan_final_run_skips_shared_hero_chest(self):
        for key in ('f1004','f1005'):
            with self.subTest(catalog_id=key):
                runner=object.__new__(Runner)
                runner.cfg={'catalog_id':key,'restart':[{}, {}, {}],'load_wait':12}
                runner.control=Mock();runner.recover=Mock();runner.emit=Mock();runner.log=Mock()
                runner.restart()
                runner.recover.assert_not_called();runner.control.wait.assert_not_called()

    def test_recorded_moonclaw_and_labregan_free_open_and_reward_proof(self):
        for dungeon in ('moonclaw','labregan'):
            with self.subTest(dungeon=dungeon):
                image=Image.open(ROOT/f'{dungeon}-solo-loot-open.png')
                action,hit=reward_action(image)
                self.assertEqual(action,'open')
                self.assertTrue(305<hit.x<480 and 930<hit.y<992)
                # A visible Open button never substitutes for a Free label.
                covered=image.copy()
                ImageDraw.Draw(covered).rectangle((270,877,520,928),fill=(223,205,181))
                self.assertEqual(reward_action(covered),('not-free',None))
                image=Image.open(ROOT/f'{dungeon}-solo-loot-confirm.png')
                action,hit=reward_action(image)
                self.assertEqual(action,'confirm')
                self.assertTrue(290<hit.x<490 and 810<hit.y<885)
                covered=image.copy()
                ImageDraw.Draw(covered).rectangle((210,325,580,480),fill=(90,95,90))
                self.assertEqual(reward_action(covered),(None,None))

    def test_recorded_moonclaw_and_labregan_world_chests(self):
        for dungeon,bounds in [('moonclaw',(225,600,363,710)),
                               ('labregan',(150,570,280,680))]:
            with self.subTest(dungeon=dungeon):
                image=Image.open(ROOT/f'{dungeon}-solo-loot-world.png')
                hit=world_chest(image,None,0)
                self.assertIsNotNone(hit)
                left,top,right,bottom=bounds
                self.assertTrue(left<hit.x<right and top<hit.y<bottom)
                covered=image.copy()
                ImageDraw.Draw(covered).rectangle(bounds,fill=(90,95,90))
                self.assertIsNone(world_chest(covered,None,0))

    def test_sequence_waits_for_each_screen_and_verifies_return(self):
        frames={t:Image.open(ROOT/f'solo-loot-{t}.png') for t in (102,108,181)}
        runner=object.__new__(Runner);runner.cfg={'panel':PANEL}
        runner.control=Mock();runner.emit=Mock();runner.log=Mock();runner.tap=Mock()
        runner.screen=Mock(side_effect=[frames[t] for t in (102,102,108,108,181,181,102)])
        runner.ensure_dungeon_screen=Mock();runner.visible=Mock(return_value={0:None})
        skull=matches(frames[102],Image.open(assets()/'skull.png'),PANEL,.84)[0]
        runner.row_status=Mock(return_value=('skull',skull))
        runner.restore_boss_panel=Mock()
        # This recorded sequence has an unobstructed chest. The list is open
        # for initial skull verification and hidden for the subsequent search.
        controls=iter([None,None,True,None,True])
        with patch('legion.engine.time.monotonic',side_effect=range(100,150)), \
                patch('legion.engine.dungeon_visible',return_value=True), \
                patch('legion.engine.panel_control',side_effect=lambda *a:next(controls)):
            runner.collect_solo_chest(0,drain=False)
        self.assertEqual(runner.tap.call_count,3)
        self.assertIn('confirmation closed',runner.log.call_args.args[0])

    def test_obscured_chest_hides_panel_without_seeking_skull_again(self):
        runner=object.__new__(Runner);runner.cfg={'panel':PANEL}
        runner.control=Mock();runner.emit=Mock();runner.log=Mock();runner.tap=Mock()
        runner.ensure_dungeon_screen=Mock();runner.visible=Mock(return_value={1:None})
        runner.row_status=Mock(return_value=('skull',None));runner.seek=Mock()
        runner.toggle_boss_panel=Mock(return_value=True);runner.restore_boss_panel=Mock()
        runner.screen=Mock(side_effect=['covered','hidden','hidden','reward','reward','returned'])
        hit=Mock(x=240,y=800)
        def panel(image,box,kind):
            return hit if (image=='covered' and kind=='collapse' or
                           image=='hidden' and kind=='expand') else None
        def reward(image):return ('confirm',hit) if image=='reward' else (None,None)
        with patch('legion.engine.panel_control',side_effect=panel), \
                patch('legion.engine.dungeon_visible',return_value=True), \
                patch('legion.solo_loot.reward_action',side_effect=reward), \
                patch('legion.solo_loot.world_chest',return_value=hit) as chest, \
                patch('legion.engine.time.monotonic',side_effect=range(100,150)):
            runner.collect_solo_chest(1,drain=False)
        runner.toggle_boss_panel.assert_called_once_with('covered','collapse')
        self.assertEqual(runner.row_status.call_count,1)
        runner.seek.assert_not_called()
        self.assertEqual(runner.tap.call_count,2)
        self.assertEqual(chest.call_count,2)
        self.assertTrue(all(call.args[1] is None for call in chest.call_args_list))
        runner.restore_boss_panel.assert_called_once()

    def test_live_boss_never_gets_a_chest_click(self):
        runner=object.__new__(Runner);runner.cfg={'panel':PANEL}
        runner.control=Mock();runner.emit=Mock();runner.tap=Mock()
        runner.screen=Mock(return_value=Image.open(ROOT/'solo-loot-102.png'))
        runner.ensure_dungeon_screen=Mock();runner.visible=Mock(return_value={0:None})
        runner.row_status=Mock(return_value=('go',None))
        with self.assertRaises(RunError):runner.collect_solo_chest(0,drain=False)
        runner.tap.assert_not_called()

    def test_final_solo_run_does_not_search_for_hero_reward_chest(self):
        runner=object.__new__(Runner)
        runner.cfg={'catalog_id':'f1003','restart':[{}, {}, {}],'load_wait':12}
        runner.control=Mock();runner.recover=Mock();runner.emit=Mock();runner.log=Mock()
        runner.restart()
        runner.recover.assert_not_called();runner.control.wait.assert_not_called()

    def test_solo_repeat_retains_original_restart_step_numbers(self):
        runner=object.__new__(Runner)
        runner.cfg={'catalog_id':'f1003','restart':[{'name':str(i)} for i in range(9)],'load_wait':12}
        runner.control=Mock();runner.emit=Mock();runner.log=Mock();runner.restart_step=Mock()
        runner.recover=lambda fn:fn()
        runner.restart()
        self.assertEqual([call.args[0] for call in runner.restart_step.call_args_list],list(range(3,9)))

    def test_resume_does_not_reseek_confirmed_skulls_for_mob_clearing(self):
        runner=object.__new__(Runner)
        runner.cfg={'runs':1,'bosses':2,'clear_mobs':True,'restart':[]}
        runner.skull_order=False;runner.control=Mock();runner.emit=Mock();runner.log=Mock()
        runner.seek=Mock(return_value=('skull',None));runner.start_encounter=Mock()
        runner.clear_approach=Mock();runner.restore_boss_panel=Mock()
        runner.recover=lambda fn:fn()
        runner.run()
        self.assertEqual([call.args[0] for call in runner.seek.call_args_list],[0,1])
        runner.start_encounter.assert_not_called()
        runner.clear_approach.assert_not_called()


if __name__=='__main__':unittest.main()
