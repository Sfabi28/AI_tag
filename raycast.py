import pygame
import math
from settings import *

class Raycast:
    def __init__(self, x, y, img, is_seeker=False):
        self.x = x
        self.y = y
        self.angle = 0
        self.speed = 3
        self.img = img
        self.is_seeker = is_seeker
        self.radars = [] 
        self.rect = pygame.Rect(x, y, AGENT_SCALE[0], AGENT_SCALE[1])

    def cast_rays(self, wall_mask, max_dist=300):
        self.radars.clear()
        angles = [-90, -45, 0, 45, 90]
        
        for relative_angle in angles:
            angle_rad = math.radians(self.angle + relative_angle)
            
            step_dist = 5
            dx = math.cos(angle_rad) * step_dist
            dy = -math.sin(angle_rad) * step_dist
            
            curr_x, curr_y = self.x + 15, self.y + 15
            dist = 0
            
            while dist < max_dist:
                curr_x += dx
                curr_y += dy
                dist += step_dist
                
                if curr_x < 0 or curr_x >= SCREEN_WIDTH or curr_y < 0 or curr_y >= SCREEN_HEIGHT:
                    break
                
                if wall_mask[int(curr_x), int(curr_y)]:
                    break
            
            self.radars.append(((int(curr_x), int(curr_y)), int(dist)))

    def draw(self, display):
        rotated_img = pygame.transform.rotate(self.img, self.angle)
        new_rect = rotated_img.get_rect(center=self.rect.center)
        display.blit(rotated_img, new_rect.topleft)