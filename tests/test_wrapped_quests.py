"""Live tracker crop plus synthetic reflow and NPC-font checks."""
import unittest

import numpy as np
from PIL import Image,ImageDraw

from legion.quests import observe,QuestPolicy,Action,same_title,trimmed
from test_quests import fixture


class WrappedQuestTests(unittest.TestCase):
    def test_live_wrapped_parenthesis_is_followed_and_matches_npc(self):
        world=observe(fixture('wrapped-curse'));self.assertEqual(len(world.labels),1)
        quest=world.labels[0];self.assertGreater(quest.box[3],25);self.assertFalse(quest.ready)
        p=QuestPolicy();a=p.next(world,0);self.assertEqual(a.kind,'follow');p.sent(a,0)
        npc=observe(fixture('curse-npc-synthetic'))
        self.assertTrue(same_title(quest.mask,npc.labels[0].mask))
        self.assertFalse(same_title(quest.mask,observe(fixture('npc-native')).labels[0].mask))
        self.assertEqual(p.next(npc,5).kind,'quest')
        p.sent(Action('quest',npc.labels[0].point),5)
        detail=observe(fixture('curse-complete'))
        self.assertEqual(len(detail.labels),1)
        self.assertTrue(same_title(quest.mask,detail.labels[0].mask))
        self.assertIsNotNone(detail.complete)
        self.assertEqual(p.next(detail,7).kind,'complete')

    def test_objective_below_last_line_controls_readiness(self):
        im=fixture('wrapped-curse');original=observe(im).labels[0]
        ImageDraw.Draw(im).rectangle((15,1036,42,1047),fill=(0,235,0))
        q=observe(im).labels[0];self.assertTrue(q.ready)
        self.assertTrue(same_title(original.mask,q.mask))
        p=QuestPolicy();p.sent(p.next(observe(fixture('wrapped-curse')),0),0)
        self.assertEqual(p.next(observe(im),3).kind,'return')

    def test_missing_closing_parenthesis_is_not_assumed(self):
        im=fixture('wrapped-curse');im.paste((70,65,50),(26,991,255,1010))
        self.assertFalse(observe(im).labels)

    def test_marker_on_next_line_and_name_wrapped_in_three_lines(self):
        original=observe(fixture('wrapped-curse')).labels[0].mask
        # Split the reconstructed title at a word gap and before the marker.
        for cuts in ((127,),(68,127)):
            im=fixture('wrapped-curse');im.paste((70,65,50),(26,965,255,1060))
            chunks=np.split(original,cuts,axis=1)
            for i,chunk in enumerate(chunks):
                chunk=trimmed(chunk);ink=Image.new('RGB',(chunk.shape[1],chunk.shape[0]),(35,163,240))
                im.paste(ink,(32,968+22*i),Image.fromarray(chunk))
            q=observe(im).labels
            self.assertEqual(len(q),1,cuts);self.assertTrue(same_title(q[0].mask,original),cuts)

    def test_distant_blue_line_cannot_complete_a_repeat_marker(self):
        im=fixture('wrapped-curse');tail=im.crop((26,992,255,1006))
        im.paste((70,65,50),(26,992,255,1006));im.paste(tail,(26,1030))
        self.assertFalse(observe(im).labels)


if __name__=='__main__':unittest.main()
