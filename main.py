import pygame
import sys
import math
import os
import torch
import torch.nn as nn
from constants import *
from track import Track
from car import Car

def format_time(ms):
    minutes = ms // 60000
    seconds = (ms % 60000) // 1000
    cents = (ms % 1000) // 10
    return f"{minutes:02}:{seconds:02}.{cents:02}"

def draw_play_button(surface, x, y, camera_x, camera_y, is_hovered):
    screen_x = int(x - camera_x)
    screen_y = int(y - camera_y)
    if is_hovered:
        pygame.draw.circle(surface, (255, 100, 100), (screen_x, screen_y), 175)
    pygame.draw.circle(surface, (220, 20, 20), (screen_x, screen_y), 150)
    p1 = (screen_x - 30, screen_y - 60)
    p2 = (screen_x - 30, screen_y + 60)
    p3 = (screen_x + 75, screen_y)
    pygame.draw.polygon(surface, (255, 255, 255), [p1, p2, p3])

# --- LE CERVEAU DE L'IA (Nécessaire pour le Fantôme) ---
class Brain(nn.Module):
    def __init__(self):
        super(Brain, self).__init__()
        self.fc1 = nn.Linear(6, 12)
        self.fc2 = nn.Linear(12, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return torch.tanh(self.fc2(x))

def main():
    pygame.init()
    info = pygame.display.Info()
    screen_w, screen_h = info.current_w, info.current_h
    screen = pygame.display.set_mode((screen_w, screen_h), pygame.NOFRAME)
    pygame.display.set_caption("AI Racing Game - Mode Joueur")
    clock = pygame.time.Clock()
    
    font = pygame.font.Font(None, 48)
    big_font = pygame.font.Font(None, 74)
    small_font = pygame.font.Font(None, 32)

    track = Track(map_path="assets/map/race.tmx")
    checkpoints = track.get_checkpoints()
    start_x, start_y = track.get_spawn_point()
    
    map_width_px = track.width_tiles * track.tile_size
    map_height_px = track.height_tiles * track.tile_size

    COLORS = ["red", "blue", "green", "yellow", "black"]
    color_idx = 0

    car = Car(start_x, start_y, couleur=COLORS[color_idx], i=1)

    # --- CHARGEMENT DU FANTÔME ---
    ghost_brain = None
    ghost_car = None
    if os.path.exists("best_brain.pth"):
        print("Fantôme IA trouvé ! Chargement du profil...")
        ghost_brain = Brain()
        ghost_brain.load_state_dict(torch.load("best_brain.pth"))
        ghost_brain.eval() # On bloque le mode entraînement
        # Le fantôme sera en voiture Noire (i=1)
        ghost_car = Car(start_x, start_y, couleur="black", i=1, is_ai=True)

    play_x = start_x + 50
    play_y = start_y

    state = "MENU"
    start_time = 0
    pause_start_time = 0
    elapsed_time = 0

    running = True
    while running:
        dist_to_button = math.hypot(car.x - play_x, car.y - play_y)
        on_play_button = dist_to_button < 165

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            if event.type == pygame.KEYDOWN:
                if state == "MENU":
                    if event.key == pygame.K_SPACE and on_play_button:
                        state = "PLAY"
                        car.reset(start_x, start_y)
                        if ghost_car:
                            ghost_car.reset(start_x, start_y)
                        elapsed_time = 0
                    elif event.key == pygame.K_ESCAPE:
                        state = "SETTINGS"
                        
                elif state == "PLAY":
                    if event.key == pygame.K_ESCAPE:
                        state = "PAUSE"
                        pause_start_time = pygame.time.get_ticks()
                        
                elif state == "PAUSE" or state == "SETTINGS":
                    if event.key == pygame.K_ESCAPE:
                        if state == "PAUSE":
                            state = "PLAY"
                            start_time += (pygame.time.get_ticks() - pause_start_time)
                        elif state == "SETTINGS":
                            state = "MENU"
                            
                    elif event.key == pygame.K_RIGHT:
                        color_idx = (color_idx + 1) % len(COLORS)
                        car.change_color(COLORS[color_idx])
                    elif event.key == pygame.K_LEFT:
                        color_idx = (color_idx - 1) % len(COLORS)
                        car.change_color(COLORS[color_idx])
                        
                elif state == "FINISH":
                    if event.key == pygame.K_r:
                        state = "MENU"
                        car.reset(start_x, start_y)
                        if ghost_car:
                            ghost_car.reset(start_x, start_y)
                        elapsed_time = 0

        if state == "MENU" or state == "PLAY":
            car.handle_keys()
            car.update(track)
            
            if state == "PLAY":
                just_started = car.check_checkpoints(checkpoints)
                if just_started:
                    start_time = pygame.time.get_ticks()
                
                if car.race_started and not car.is_finished:
                    elapsed_time = pygame.time.get_ticks() - start_time
                
                if car.is_finished:
                    state = "FINISH"

                # --- PHYSIQUE ET INTELLIGENCE DU FANTÔME ---
                if ghost_car and ghost_brain and not ghost_car.is_dead:
                    # Le fantôme regarde la route
                    radars = ghost_car.get_sensors(track)
                    inputs = radars + [ghost_car.speed / MAX_SPEED_ASPHALT]
                    input_tensor = torch.tensor(inputs, dtype=torch.float32)
                    
                    # Le fantôme réfléchit
                    with torch.no_grad():
                        output = ghost_brain(input_tensor)
                        accel_cmd = output[0].item()
                        steer_cmd = output[1].item()
                        
                    # Le fantôme conduit !
                    ghost_car.ai_drive(accel_cmd, steer_cmd)
                    ghost_car.update(track)
                    ghost_car.check_checkpoints(checkpoints)

                    # Le fantôme valide son départ en franchissant la ligne
                    if ghost_car.current_checkpoint == 0 and ghost_car.lap == 0:
                        ghost_car.race_started = True

        if state in ["MENU", "PLAY", "PAUSE", "SETTINGS"]:
            camera_x = max(0, min(car.x - SCREEN_WIDTH / 2, map_width_px - SCREEN_WIDTH))
            camera_y = max(0, min(car.y - SCREEN_HEIGHT / 2, map_height_px - SCREEN_HEIGHT))

            screen.fill((0, 0, 0))
            track.draw(screen, camera_x, camera_y)
            
            if state == "MENU":
                draw_play_button(screen, play_x, play_y, camera_x, camera_y, on_play_button)
                menu_text = big_font.render("MENU PRINCIPAL", True, (255, 255, 255))
                screen.blit(menu_text, (20, 20))
                
            # NOUVEAU : On dessine le fantôme (en semi-transparent) EN DESSOUS du joueur
            if ghost_car and state in ["PLAY", "PAUSE", "SETTINGS"]:
                # alpha=128 le rend à moitié transparent !
                ghost_car.draw(screen, camera_x, camera_y, draw_radars=False, alpha=128)

            car.draw(screen, camera_x, camera_y)

            if state in ["PLAY", "PAUSE", "SETTINGS"] and state != "MENU":
                ui_surface = pygame.Surface((250, 140)) # Agrandit l'UI pour ajouter le texte du fantôme
                ui_surface.set_alpha(150)
                ui_surface.fill((0, 0, 0))
                screen.blit(ui_surface, (SCREEN_WIDTH - 260, 10))

                time_text = font.render(format_time(elapsed_time), True, (255, 255, 255))
                display_lap = car.lap if car.lap > 0 else 1
                lap_text = font.render(f"Tour {display_lap}/{MAX_LAPS}", True, (255, 215, 0))
                
                screen.blit(time_text, (SCREEN_WIDTH - 240, 20))
                screen.blit(lap_text, (SCREEN_WIDTH - 240, 60))
                
                # Affiche le statut du Fantôme
                ghost_txt = small_font.render("Fantôme IA : " + ("Actif" if ghost_car else "Inactif"), True, (150, 255, 150) if ghost_car else (255, 100, 100))
                screen.blit(ghost_txt, (SCREEN_WIDTH - 240, 110))

            if state == "PAUSE" or state == "SETTINGS":
                dark = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
                dark.set_alpha(150)
                dark.fill((0, 0, 0))
                screen.blit(dark, (0, 0))
                
                titre = "PAUSE" if state == "PAUSE" else "PARAMÈTRES"
                t1 = big_font.render(titre, True, (255, 255, 255))
                screen.blit(t1, t1.get_rect(center=(SCREEN_WIDTH/2, 150)))
                
                c_txt = font.render(f"Couleur de la voiture : < {COLORS[color_idx].upper()} >", True, (255, 215, 0))
                screen.blit(c_txt, c_txt.get_rect(center=(SCREEN_WIDTH/2, 300)))

        elif state == "FINISH":
            screen.fill((20, 50, 20))
            t1 = big_font.render("COURSE TERMINÉE !", True, (255, 255, 255))
            t2 = font.render(f"Temps total : {format_time(elapsed_time)}", True, (255, 215, 0))
            t3 = font.render("Appuyez sur 'R' pour retourner au Menu", True, (200, 200, 200))
            
            screen.blit(t1, t1.get_rect(center=(SCREEN_WIDTH/2, SCREEN_HEIGHT/2 - 80)))
            screen.blit(t2, t2.get_rect(center=(SCREEN_WIDTH/2, SCREEN_HEIGHT/2)))
            screen.blit(t3, t3.get_rect(center=(SCREEN_WIDTH/2, SCREEN_HEIGHT/2 + 80)))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()