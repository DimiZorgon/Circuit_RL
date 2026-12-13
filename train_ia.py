import pygame
import sys
import torch
import torch.nn as nn
import copy
import random
import json
from constants import *
from track import Track
from car import Car

def format_time(ms):
    minutes = int(ms // 60000)
    seconds = int((ms % 60000) // 1000)
    cents = int((ms % 1000) // 10)
    return f"{minutes:02}:{seconds:02}.{cents:02}"

class Brain(nn.Module):
    def __init__(self):
        super(Brain, self).__init__()
        self.fc1 = nn.Linear(6, 12)
        self.fc2 = nn.Linear(12, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return torch.tanh(self.fc2(x))

def mutate(brain, mutation_rate=0.1):
    mutated_brain = copy.deepcopy(brain)
    with torch.no_grad():
        for param in mutated_brain.parameters():
            if len(param.shape) == 2: 
                noise = torch.randn_like(param) * mutation_rate
                param.add_(noise)
    return mutated_brain

def main():
    pygame.init()
    
    info = pygame.display.Info()
    screen_w, screen_h = info.current_w, info.current_h
    screen = pygame.display.set_mode((screen_w, screen_h), pygame.NOFRAME)
    
    pygame.display.set_caption("AI Training - Algorithme Génétique")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 40)
    big_font = pygame.font.Font(None, 74)

    track = Track(map_path="assets/map/race.tmx")
    checkpoints = track.get_checkpoints()
    start_x, start_y = track.get_spawn_point()

    POPULATION_SIZE = 50
    generation = 1
    best_brain_ever = Brain()
    best_score_ever = -9999
    
    fitness_history = [] 
    
    fast_mode = False
    gen_frames = 0 

    camera_locked = True
    camera_zoom = 0.6  
    dragging = False
    last_mouse_pos = (0, 0)
    camera_x, camera_y = 0, 0

    def create_population(best_brain=None):
        agents = []
        couleurs_dispos = ["black", "blue", "red", "yellow"]
        
        for i in range(POPULATION_SIZE):
            c = random.choice(couleurs_dispos)
            num = random.randint(1, 5)
            
            car = Car(start_x, start_y, couleur=c, i=num, is_ai=True)
            
            if best_brain is None:
                brain = Brain()
            else:
                if i == 0:
                    brain = copy.deepcopy(best_brain)
                    car.couleur = "green" 
                    car.load_sprite()
                else:
                    brain = mutate(best_brain, mutation_rate=0.15)
                    
            agents.append({"car": car, "brain": brain})
            
        return agents
    

    agents = create_population()
    state = "TRAIN"

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    state = "PAUSE" if state == "TRAIN" else "TRAIN"
                elif event.key == pygame.K_v and state == "PAUSE":
                    fast_mode = not fast_mode
                elif event.key == pygame.K_c:
                    camera_locked = True 
            
            if state == "TRAIN":
                if event.type == pygame.MOUSEWHEEL:
                    camera_zoom += event.y * 0.05
                    camera_zoom = max(0.1, min(camera_zoom, 2.0)) 
                    
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button in (1, 3): 
                        dragging = True
                        camera_locked = False
                        last_mouse_pos = event.pos
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button in (1, 3):
                        dragging = False
                elif event.type == pygame.MOUSEMOTION:
                    if dragging:
                        dx = (event.pos[0] - last_mouse_pos[0]) / camera_zoom
                        dy = (event.pos[1] - last_mouse_pos[1]) / camera_zoom
                        camera_x -= dx
                        camera_y -= dy
                        last_mouse_pos = event.pos

        if state == "TRAIN":
            steps_per_frame = 20 if fast_mode else 1
            
            for _ in range(steps_per_frame):
                all_dead = True
                gen_frames += 1 
                
                for agent in agents:
                    car = agent["car"]
                    brain = agent["brain"]
                    
                    if not car.is_dead:
                        all_dead = False
                        
                        radars = car.get_sensors(track)
                        inputs = radars + [car.speed / MAX_SPEED_ASPHALT]
                        input_tensor = torch.tensor(inputs, dtype=torch.float32)
                        
                        with torch.no_grad():
                            output = brain(input_tensor)
                            accel_cmd = output[0].item()
                            steer_cmd = output[1].item()
                            
                        car.ai_drive(accel_cmd, steer_cmd)
                        car.update(track)
                        car.check_checkpoints(checkpoints)

                        if car.current_checkpoint == 0 and car.lap == 0:
                            car.race_started = True

                if all_dead:
                    for a in agents:
                        a["score"] = a["car"].fitness

                    # --- NOUVEAU : Récupération du meilleur temps ---
                    finishers = [a for a in agents if a["car"].is_finished]
                    if finishers:
                        # On trouve le gagnant avec le minimum de frames
                        best_finisher = min(finishers, key=lambda a: a["car"].race_time_frames)
                        best_time_ms = best_finisher["car"].race_time_frames * (1000 / FPS)
                        best_time_str = format_time(best_time_ms)
                        best_time_sec = round(best_time_ms / 1000, 2)
                    else:
                        best_time_str = None
                        best_time_sec = None

                    # Tri des scores
                    agents.sort(key=lambda x: x["score"], reverse=True)
                    best_agent = agents[0]
                    
                    best_score = best_agent["score"]
                    avg_score = sum(a["score"] for a in agents) / POPULATION_SIZE
                    
                    print(f"Gen {generation} | Meilleur Score : {best_score:.2f} | Moyenne : {avg_score:.2f}")
                    if best_time_sec:
                        print(f"--> 🏁 GAGNANT ! Temps record des 3 tours : {best_time_str}")
                    
                    # Mise à jour du JSON avec les statistiques de temps
                    fitness_history.append({
                        "generation": generation,
                        "best_score": round(float(best_score), 2),
                        "average_score": round(float(avg_score), 2),
                        "best_time_sec": best_time_sec,
                        "best_time_formatted": best_time_str
                    })
                    
                    with open("fitness_history.json", "w") as f:
                        json.dump(fitness_history, f, indent=4)

                    if best_score > best_score_ever:
                        best_score_ever = best_score
                        best_brain_ever = copy.deepcopy(best_agent["brain"])
                        torch.save(best_brain_ever.state_dict(), "best_brain.pth")

                    generation += 1
                    gen_frames = 0 
                    agents = create_population(best_brain_ever)
                    break 

            if camera_locked:
                alive_agents = [a for a in agents if not a["car"].is_dead]
                if alive_agents:
                    leader = max(alive_agents, key=lambda a: a["car"].fitness)["car"]
                else:
                    leader = agents[0]["car"]
                    
                view_w = screen_w / camera_zoom
                view_h = screen_h / camera_zoom
                camera_x = leader.x - view_w / 2
                camera_y = leader.y - view_h / 2

            screen.fill((20, 20, 20)) 
            track.draw(screen, camera_x, camera_y, zoom=camera_zoom)
            
            for i, agent in enumerate(agents):
                show_radar = (i == 0 and camera_locked) 
                agent["car"].draw(screen, camera_x, camera_y, draw_radars=show_radar, zoom=camera_zoom)

            ui_left = pygame.Surface((350, 150))
            ui_left.set_alpha(200)
            screen.blit(ui_left, (20, 20))
            
            screen.blit(font.render(f"Génération : {generation}", True, (255, 255, 255)), (30, 30))
            en_vie = sum(1 for a in agents if not a["car"].is_dead)
            screen.blit(font.render(f"En vie : {en_vie}/{POPULATION_SIZE}", True, (255, 215, 0)), (30, 70))
            
            if not camera_locked:
                screen.blit(font.render("Caméra Libre ('C' = Centrer)", True, (100, 200, 255)), (30, 110))
            elif fast_mode:
                screen.blit(font.render("VITESSE x20 ACTIVE", True, (255, 50, 50)), (30, 110))

            ui_right = pygame.Surface((300, 150))
            ui_right.set_alpha(200)
            screen.blit(ui_right, (screen_w - 320, 20))
            
            simulated_ms = gen_frames * (1000 / FPS)
            time_txt = font.render(format_time(simulated_ms), True, (255, 255, 255))
            
            best_alive = max(agents, key=lambda a: a["car"].fitness)["car"]
            display_lap = best_alive.lap if best_alive.lap > 0 else 1
            
            lap_txt = font.render(f"Tour : {display_lap}/{MAX_LAPS}", True, (255, 215, 0))
            score_txt = font.render(f"Score : {int(best_alive.fitness)}", True, (150, 255, 150))
            
            screen.blit(time_txt, (screen_w - 300, 30))
            screen.blit(lap_txt, (screen_w - 300, 70))
            screen.blit(score_txt, (screen_w - 300, 110))

        elif state == "PAUSE":
            dark = pygame.Surface((screen_w, screen_h))
            dark.set_alpha(150)
            screen.blit(dark, (0, 0))
            
            t1 = big_font.render("ENTRAÎNEMENT EN PAUSE", True, (255, 255, 255))
            screen.blit(t1, t1.get_rect(center=(screen_w/2, screen_h/2 - 100)))
            
            v_txt = font.render(f"Appuyez sur 'V' pour changer la Vitesse (Actuel: {'x20' if fast_mode else 'x1'})", True, (255, 215, 0))
            screen.blit(v_txt, v_txt.get_rect(center=(screen_w/2, screen_h/2 + 50)))
            
            esc_txt = font.render("Appuyez sur ECHAP pour reprendre", True, (200, 200, 200))
            screen.blit(esc_txt, esc_txt.get_rect(center=(screen_w/2, screen_h/2 + 150)))

        pygame.display.flip()
        clock.tick(0 if fast_mode else FPS)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()