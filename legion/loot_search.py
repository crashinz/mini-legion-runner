"""Return to the encounter when a retreat leaves solo loot offscreen."""
import numpy as np
from .avoidance import DodgePlan
from .combat_panel import dungeon_visible,boss_bar
from .leader import LeaderPosition
from .positions import waypoint,valid_point
from .preclear import encounter_point
from .joystick import escape_gesture


def search_goal(config,index,positioning=None):
    profile=getattr(positioning,'profile',None)
    if isinstance(profile,dict) and valid_point(profile.get('fight')):
        return np.array(profile['fight'],dtype=float)
    return encounter_point(config,index)


class LootSearch:
    def __init__(self,navigator,goal):
        self.navigator=navigator;self.goal=goal
        # Two lossless captures plus chest recognition can span two seconds.
        # Dispatch separately requires the newest capture to be under 0.9s old.
        self.leader=LeaderPosition(max_gap=4.)

    def gesture(self,image,captured):
        if self.navigator is None or self.goal is None or not dungeon_visible(image) or boss_bar(image):return None
        view=self.navigator.locate(image,None)
        if view is None:return None
        anchor=self.leader.locate(image,view,captured)
        if anchor is None:return None
        world=view.screen_to_map@np.array([*anchor,1.])
        if np.linalg.norm(world-self.goal)<100:return None
        danger=np.zeros((image.height,image.width),np.uint8)
        plan=DodgePlan('clear',danger,anchor)
        target=waypoint(image,plan,view,self.navigator,self.goal,None,danger,joystick=True)
        if target is None:return None
        plan=DodgePlan('candidate',danger,anchor,target[0],mapped_ground=view.walkable,
                       screen_to_map=view.screen_to_map,purpose='preclear',leader_verified=True)
        return escape_gesture(image,plan)
