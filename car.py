import pygame
import math
from constants import *

class Car:
    def __init__(self, x, y, couleur="red", i=1, is_ai=False):
        self.x = x
        self.y = y
        self.angle = 90
        self.speed = 0
        
        self.couleur = couleur
        self.i = i
        self.is_ai = is_ai
        
        self.load_sprite()

        # Variables de course
        self.current_checkpoint = 0
        self.lap = 0
        self.race_started = False
        self.is_finished = False
        
        # --- NOUVEAU : Chronomètre exact ---
        self.race_time_frames = 0 

        # --- IA & Survie ---
        self.is_dead = False
        self.grass_penalty = 0
        self.frames_since_last_checkpoint = 0
        self.fitness = 0
        
        # Radars
        self.sensor_points = []
        self.sensor_distances = [1.0] * 5

    def load_sprite(self):
        sprite_path = f"assets/Cars/car_{self.couleur}_{self.i}.png"
        self.original_image = pygame.image.load(sprite_path).convert_alpha()
        self.original_image = pygame.transform.rotate(self.original_image, -90)
        self.width = self.original_image.get_width()
        self.length = self.original_image.get_height()

    def change_color(self, nouvelle_couleur):
        self.couleur = nouvelle_couleur
        self.load_sprite()

    def reset(self, start_x, start_y):
        self.x = start_x
        self.y = start_y
        self.angle = 90
        self.speed = 0
        self.current_checkpoint = 0
        self.lap = 0
        self.race_started = False
        self.is_finished = False
        
        self.race_time_frames = 0 # NOUVEAU : Remise à zéro
        
        self.is_dead = False
        self.grass_penalty = 0
        self.frames_since_last_checkpoint = 0
        self.fitness = 0

    def handle_keys(self):
        if self.is_dead: return
        
        keys = pygame.key.get_pressed()
        if keys[pygame.K_UP]:
            self.speed += ACCELERATION
        elif keys[pygame.K_DOWN]:
            self.speed -= ACCELERATION
            
        if self.speed != 0:
            turn_ratio = min(abs(self.speed) / 5.0, 1.0)
            direction = 1 if self.speed > 0 else -1 
            if keys[pygame.K_LEFT]:
                self.angle += STEERING_SENSITIVITY * turn_ratio * direction
            if keys[pygame.K_RIGHT]:
                self.angle -= STEERING_SENSITIVITY * turn_ratio * direction

    def ai_drive(self, accel_cmd, steer_cmd):
        if self.is_dead: return
        
        self.speed += ACCELERATION * accel_cmd
        
        if self.speed != 0:
            turn_ratio = min(abs(self.speed) / 5.0, 1.0)
            direction = 1 if self.speed > 0 else -1
            self.angle -= steer_cmd * STEERING_SENSITIVITY * turn_ratio * direction
            
            if self.is_ai and self.race_started:
                self.fitness -= abs(steer_cmd) * 0.05

    def update(self, track):
        if self.is_dead: return

        # NOUVEAU : Incrémenter le temps si la course est en cours
        if self.race_started and not self.is_finished:
            self.race_time_frames += 1

        if self.speed > 0:
            self.speed -= FRICTION
        elif self.speed < 0:
            self.speed += FRICTION

        surface_type = track.get_tile_type(self.x, self.y)
        max_speed = MAX_SPEED_ASPHALT

        if surface_type == ID_GRASS:
            max_speed = MAX_SPEED_GRASS
            if self.is_ai:
                self.grass_penalty += 1
                self.fitness -= 0.05 
                if self.grass_penalty > 60: 
                    self.is_dead = True
                    
        elif surface_type == ID_WALL:
            if self.is_ai:
                self.is_dead = True
                return
            else:
                self.speed = -self.speed * 0.5
                self.x -= math.cos(math.radians(self.angle)) * 5
                self.y -= math.sin(math.radians(self.angle)) * 5
                return
                
        elif surface_type == ID_ASPHALT:
            if self.is_ai and self.race_started:
                self.fitness += 0.02
                self.grass_penalty = 0

        self.speed = max(min(self.speed, max_speed), -max_speed / 2)
        self.x += math.cos(math.radians(self.angle)) * self.speed
        self.y -= math.sin(math.radians(self.angle)) * self.speed

        if self.is_ai and self.race_started:
            if self.speed > 3.0:
                self.fitness += (self.speed * 0.01) 
            else:
                self.fitness -= 0.1

    def check_checkpoints(self, checkpoints):
        if not checkpoints or self.is_finished or self.is_dead:
            return False

        if self.is_ai and self.race_started:
            self.frames_since_last_checkpoint += 1
            if self.frames_since_last_checkpoint > 600:
                self.is_dead = True

        car_rect = pygame.Rect(self.x - 5, self.y - 5, 10, 10)
        target_rect = checkpoints[self.current_checkpoint]
        just_started = False

        if car_rect.colliderect(target_rect):
            if self.is_ai:
                time_bonus = max(0, 600 - self.frames_since_last_checkpoint) * 0.1
                self.fitness += 50 + time_bonus 

            self.frames_since_last_checkpoint = 0 
            
            if self.current_checkpoint == 0:
                if self.lap == 0:
                    self.lap = 1
                    self.race_started = True
                    just_started = True
                else:
                    self.lap += 1
                    if self.lap > MAX_LAPS:
                        self.lap = MAX_LAPS
                        self.is_finished = True
                        if self.is_ai:
                            self.fitness += 100 
                            self.is_dead = True 
                        return False

            self.current_checkpoint += 1
            if self.current_checkpoint >= len(checkpoints):
                self.current_checkpoint = 0

        return just_started

    def get_sensors(self, track):
        if self.is_dead: return self.sensor_distances
        
        angles = [-90, -45, 0, 45, 90] 
        max_distance = 200
        step = 5
        
        self.sensor_points = []
        self.sensor_distances = []

        for angle_offset in angles:
            ray_angle = math.radians(self.angle + angle_offset)
            current_x = self.x
            current_y = self.y
            distance = 0
            hit = False

            while distance < max_distance and not hit:
                current_x += math.cos(ray_angle) * step
                current_y -= math.sin(ray_angle) * step
                distance += step
                
                t_type = track.get_tile_type(current_x, current_y)
                if t_type == ID_WALL or t_type == ID_GRASS:
                    hit = True
            
            self.sensor_points.append((current_x, current_y))
            self.sensor_distances.append(distance / max_distance)

        return self.sensor_distances

    def draw(self, surface, camera_x, camera_y, draw_radars=False, zoom=1.0, alpha=255):
        if self.is_dead: return 

        rotated_image = pygame.transform.rotate(self.original_image, self.angle)
        
        if zoom != 1.0:
            new_w = int(rotated_image.get_width() * zoom)
            new_h = int(rotated_image.get_height() * zoom)
            rotated_image = pygame.transform.scale(rotated_image, (new_w, new_h))
            
        if alpha < 255:
            rotated_image.set_alpha(alpha)
            
        screen_x = int((self.x - camera_x) * zoom)
        screen_y = int((self.y - camera_y) * zoom)
        
        rect = rotated_image.get_rect(center=(screen_x, screen_y))
        surface.blit(rotated_image, rect.topleft)

        if draw_radars and self.sensor_points:
            car_center_x = int((self.x - camera_x) * zoom)
            car_center_y = int((self.y - camera_y) * zoom)
            for point in self.sensor_points:
                end_x = int((point[0] - camera_x) * zoom)
                end_y = int((point[1] - camera_y) * zoom)
                thickness = max(1, int(1 * zoom))
                dot_size = max(1, int(3 * zoom))
                pygame.draw.line(surface, (0, 255, 0), (car_center_x, car_center_y), (end_x, end_y), thickness)
                pygame.draw.circle(surface, (255, 0, 0), (end_x, end_y), dot_size)