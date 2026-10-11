"""Solo boss chests: recognize the free opening before authorizing a click."""
from functools import lru_cache
from PIL import Image
from .config import assets
from .vision import matches


def solo_dungeon(config):
    return config.get('catalog_id') in ('f1001','f1002','f1003','f1004','f1005')


@lru_cache(maxsize=32)
def template(name):
    return Image.open(assets()/'solo-loot'/f'{name}.png').convert('RGB')


def reward_action(image):
    from .quests import template as quest_template
    def find(target,box,threshold=.87):
        hits=matches(image,target,box,threshold,scales=(.95,1,1.05))
        return max(hits,key=lambda h:h.score) if hits else None
    # The reward banner is intentionally dimmed behind the item modal; use
    # its specific appearance only to authorize dismissing that modal.
    if find(template('reward-behind-item'),(.22,.22,.76,.38)):
        if find(template('item-type'),(.22,.38,.75,.63)):
            close=find(template('tap-close'),(.28,.64,.73,.77))
            if close:return 'dismiss-item',close
    if find(quest_template('gratz'),(.22,.22,.76,.38)):
        hit=find(quest_template('confirm'),(.30,.54,.68,.68))
        if hit:return 'confirm',hit
    if find(template('title'),(.30,.25,.70,.33)):
        # The same dialog also offers paid openings. Never infer free from its
        # title, its orange button, or a previously observed reward screen.
        free=find(template('free'),(.34,.61,.66,.68))
        # The game displays this alternate label only while the boss's daily
        # free opening remains. Match the entire phrase, including Free.
        vip_free=find(template('vip-free'),(.25,.61,.75,.68),.94)
        if not free and not vip_free:
            return 'not-free',None
        hit=find(template('open'),(.36,.66,.64,.73))
        if hit:return 'open',hit
    return None,None


def unavailable_close(image):
    if reward_action(image)[0]!='not-free':return None
    hits=matches(image,template('dialog-close'),(.84,.23,.95,.29),.92,scales=(.95,1,1.05))
    return max(hits,key=lambda h:h.score) if hits else None


def ticket_open(image):
    """Recognize exactly one DG ticket, separate from permission to spend it."""
    import numpy as np
    if reward_action(image)[0]!='not-free':return None
    icons=matches(image,template('dg-ticket'),(.30,.61,.60,.68),.94,scales=(.95,1,1.05))
    costs=matches(image,template('ticket-cost-one'),(.40,.61,.65,.68),.94,scales=(.95,1,1.05))
    for icon in icons:
        for cost in costs:
            if not 50<cost.x-icon.x<150 or abs(cost.y-icon.y)>6:continue
            # Reject a larger cost such as /10; the complete cost must end here.
            right=round(cost.x+cost.width/2)
            tail=np.asarray(image.crop((right,round(cost.y-10),right+20,round(cost.y+10))))
            if (tail.max(axis=2)<100).sum()>4:continue
            balance=np.asarray(image.crop((round(icon.x+icon.width/2),round(cost.y-12),
                                            round(cost.x-cost.width/2),round(cost.y+12))),dtype=np.int16)
            # The affordable balance is green; a red/absent balance is ineligible.
            if not balance.size:continue
            r,g,b=balance.transpose(2,0,1)
            if ((g>150)&(g-r>60)&(g-b>60)).sum()<12:continue
            hits=matches(image,template('open'),(.36,.66,.64,.73),.87,scales=(.95,1,1.05))
            if hits:return max(hits,key=lambda h:h.score)
    return None


def world_chest(image,panel,candidate_index=None,attempt=0):
    # DG Goal's little chest opens a drops preview, not the collectible chest.
    # The spawned chest can be partly behind the mage; recognize its wooden
    # side or gold lock and click that same visible part, outside all HUD areas.
    from .avoidance import world_mask
    allowed=world_mask(image.size,panel)
    # At the map edge the camera cannot keep the party centred. A defeated
    # boss's chest can appear above the usual combat area, below the boss HUD
    # and left of the minimap. This is loot-only, after skull verification.
    w,h=image.size
    allowed[round(h*.14):round(h*.27),round(w*.20):round(w*.68)]=255
    if panel is not None:
        left,top,right,bottom=[round(v*(w if i%2==0 else h)) for i,v in enumerate(panel)]
        allowed[max(0,top-46):min(h,bottom+12),:min(w,right+10)]=0
    found=[]
    # Snakebog's rounded chest has different artwork from the other solo
    # chests. Its lower gold-rimmed front stays exposed beneath party bars.
    for name in ('world-side','world-lock','world-lid','world-right','world-left','world-front','world-snake-lock','world-faded'):
        # Dim Mine's foreground machine makes the chest translucent. Match
        # its complete exposed front, keeping ordinary patch thresholds intact.
        threshold=.94 if name in ('world-left','world-front','world-snake-lock','world-faded') else .90
        for hit in matches(image,template(name),(.16,.14,.79,.76),threshold,scales=(.95,1,1.05)):
            x,y=round(hit.x),round(hit.y)
            if allowed[y,x]:found.append(hit)
    if not found:return None
    if candidate_index is not None:
        # Inspect one distinct world chest at a time. This only opens its
        # dialog; the separate visible Free check still authorizes payment-free loot.
        groups=[]
        for hit in sorted(found,key=lambda h:-h.score):
            group=next((g for g in groups if abs(hit.x-g[0].x)<=90 and abs(hit.y-g[0].y)<=90),None)
            if group is None:groups.append([hit])
            elif all((hit.x-old.x)**2+(hit.y-old.y)**2>=12**2 for old in group):group.append(hit)
        groups.sort(key=lambda g:(g[0].x-image.width*.5)**2+(g[0].y-image.height*.53)**2)
        if candidate_index>=len(groups):return None
        group=groups[candidate_index]
        # Artwork can extend beyond the interactive hitbox. On an unchanged
        # chest retry another currently visible matched patch of this chest;
        # never invent an offset or switch to a different chest to retry.
        return group[attempt%len(group)]
    best=max(found,key=lambda h:h.score)
    # Multiple distinct chests need disambiguation; never choose an arbitrary one.
    if any(abs(h.x-best.x)>120 or abs(h.y-best.y)>110 for h in found):return None
    return best
