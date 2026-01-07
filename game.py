import pygame
import numpy as np
import os
import math
from settings import *

from raycast import Raycast as Agent 

class TagGame:
    def __init__(self):
        pygame.init()
        self.w = SCREEN_WIDTH
        self.h = SCREEN_HEIGHT
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('AI Tag Game - Training')
        self.clock = pygame.time.Clock()
        
        base_path = "assets"
        
        
        try:
            self.map_img = pygame.image.load(os.path.join(base_path, MAP_IMAGE))
            self.map_img = pygame.transform.scale(self.map_img, (self.w, self.h))
        except:
            print("Errore caricamento map1.png. Uso sfondo bianco.")
            self.map_img = pygame.Surface((self.w, self.h)); self.map_img.fill(WHITE)

        
        self.map_array = pygame.surfarray.array3d(self.map_img)
        self.wall_mask = self.map_array.sum(axis=2) < 50

        
        try:
            
            
            self.hider_img = pygame.image.load(os.path.join(base_path, "hider.png"))
            self.hider_img = pygame.transform.scale(self.hider_img, AGENT_SCALE)
            self.hider_img = pygame.transform.scale(self.hider_img, AGENT_SCALE)

            self.seeker_img = pygame.image.load(os.path.join(base_path, "seeker.png"))
            self.seeker_img = pygame.transform.scale(self.seeker_img, AGENT_SCALE)
            self.seeker_img = pygame.transform.scale(self.seeker_img, AGENT_SCALE)
        except:
            self.hider_img = pygame.Surface(AGENT_SCALE); self.hider_img.fill(GREEN)
            self.seeker_img = pygame.Surface(AGENT_SCALE); self.seeker_img.fill(RED)

        self.reset()
        
    def reset(self):
        self.seekers = []
        self.hiders = []
        
        
        for pos in HIDERS_POS:
            x, y = pos[0], pos[1]
            ang = pos[2] if len(pos) > 2 else 0
            a = Agent(x, y, self.hider_img, is_seeker=False)
            a.angle = ang
            self.hiders.append(a)
        for pos in SEEKERS_POS:
            x, y = pos[0], pos[1]
            ang = pos[2] if len(pos) > 2 else 0
            s = Agent(x, y, self.seeker_img, is_seeker=True)
            s.angle = ang
            self.seekers.append(s)
        

        for hider in self.hiders:
            hider.cast_rays(self.wall_mask)
            
        for seeker in self.seekers:
            seeker.cast_rays(self.wall_mask)

        self.frame_iteration = 0
        self.score = 0

    
    def play_step(self, seeker_actions=[], hider_actions=[]):
        self.frame_iteration += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT: pygame.quit(); quit()

        
        seeker_rewards = []
        hider_rewards = []
        seeker_dones = []
        hider_dones = []
        seeker_reasons = []
        hider_reasons = []

        
        for i, seeker in enumerate(self.seekers):
            if i < len(seeker_actions):
                self._move_agent(seeker, seeker_actions[i])

        
        for i, hider in enumerate(self.hiders):
            if i < len(hider_actions):
                self._move_agent(hider, hider_actions[i])

        
        for seeker in self.seekers:
            reward = 0
            done = False
            if self._check_collision(seeker):
                reward = -100
                done = True
                reason = 'collision_wall'
            else:
                dist, _ = self._get_closest_target(seeker, self.hiders)
                if dist < 200:
                    reward = 0.1 + (50.0 / (dist + 5))
                    reason = 'near_hider'
                else:
                    reward = -0.1
                    reason = 'far'
                if dist < 30:
                    reward = 100
                    done = True
                    self.score += 1
                    reason = 'caught_hider'

            seeker.cast_rays(self.wall_mask)
            seeker_rewards.append(reward)
            seeker_dones.append(done)
            seeker_reasons.append(reason)

        
        for hider in self.hiders:
            reward = 0
            done = False
            if self._check_collision(hider):
                reward = -150
                done = True
                reason = 'collision_wall'
            else:
                dist, _ = self._get_closest_target(hider, self.seekers)
                if dist < 30:
                    reward = -100
                    done = True
                    reason = 'caught_by_seeker'
                elif dist < 200:
                    reward = -0.5 - (10.0 / (dist + 1))
                    reason = 'near_seeker'
                else:
                    reward = 0.2
                    reason = 'far'

            hider.cast_rays(self.wall_mask)
            hider_rewards.append(reward)
            hider_dones.append(done)
            hider_reasons.append(reason)

        
        if self.frame_iteration > 2000:
            
            seeker_dones = [True] * len(self.seekers)
            hider_dones = [True] * len(self.hiders)

        
        self.display.blit(self.map_img, (0, 0))

        for s in self.seekers:
            dist, target = self._get_closest_target(s, self.hiders)
            if target:
                center_x = s.x + 15
                center_y = s.y + 15
                
                dx = (target.x + 15) - center_x
                dy = (target.y + 15) - center_y
                angle_rad = math.atan2(dy, dx)
                
                arrow_len = 50
                end_x = center_x + math.cos(angle_rad) * arrow_len
                end_y = center_y + math.sin(angle_rad) * arrow_len
                
                pygame.draw.line(self.display, (0, 200, 0), (center_x, center_y), (end_x, end_y), 3)
                pygame.draw.circle(self.display, (0, 200, 0), (int(end_x), int(end_y)), 3)

        for h in self.hiders: h.draw(self.display)
        for s in self.seekers: s.draw(self.display)

        pygame.display.flip()
        
        
        self.clock.tick(FPS) 
        
        return seeker_rewards, seeker_dones, seeker_reasons, hider_rewards, hider_dones, hider_reasons, self.score

    

    def _move_agent(self, agent, action):
        
        if np.array_equal(action, [1, 0, 0]): agent.angle += 5
        elif np.array_equal(action, [0, 0, 1]): agent.angle -= 5
        
        
        rad = math.radians(agent.angle)
        agent.x += math.cos(rad) * agent.speed
        agent.y -= math.sin(rad) * agent.speed 
        
        
        agent.rect.topleft = (agent.x, agent.y)

    def _check_collision(self, agent):
        # Check if agent rect is outside the screen bounds
        if agent.rect.left < 0 or agent.rect.right > self.w or agent.rect.top < 0 or agent.rect.bottom > self.h:
            return True

        # Check pixels inside the agent rectangle against the wall mask
        left = max(0, int(agent.rect.left))
        right = min(self.w - 1, int(agent.rect.right) - 1)
        top = max(0, int(agent.rect.top))
        bottom = min(self.h - 1, int(agent.rect.bottom) - 1)

        for px in range(left, right + 1):
            for py in range(top, bottom + 1):
                try:
                    if self.wall_mask[px, py]:
                        return True
                except IndexError:
                    return True

        return False

    def _get_closest_target(self, me, targets):
        min_dist = 9999
        closest = None
        for t in targets:
            d = math.hypot(me.x - t.x, me.y - t.y)
            if d < min_dist:
                min_dist = d
                closest = t
        return min_dist, closest

    
    
    def get_seeker_state(self, i):
        
        return self._generate_state(self.seekers[i], self.hiders)

    def get_hider_state(self, i):
        
        return self._generate_state(self.hiders[i], self.seekers)

    def _generate_state(self, me, targets):
        state = []
        
        for r in me.radars:
            state.append(r[1] / 300.0) 
        
        dist, target = self._get_closest_target(me, targets)
        if target:
            dx = target.x - me.x
            dy = target.y - me.y
            
            rad_to_target = math.atan2(-dy, dx)
            deg_to_target = math.degrees(rad_to_target)
        
            delta_angle = deg_to_target - me.angle
            
            delta_angle = (delta_angle + 180) % 360 - 180
            
            state.append(delta_angle / 180.0)
            
            state.append(min(dist / 800.0, 1.0)) 
        else:
            state.append(0)
            state.append(0)
            
        return np.array(state, dtype=float)