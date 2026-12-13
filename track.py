import pygame
import numpy as np
import pytmx
from constants import *

class Track:
    def __init__(self, map_path="assets/map/race.tmx"):
        self.tmx_data = pytmx.load_pygame(map_path)
        
        self.width_tiles = self.tmx_data.width
        self.height_tiles = self.tmx_data.height
        self.tile_size = self.tmx_data.tilewidth
        
        self.grid = np.zeros((self.width_tiles, self.height_tiles), dtype=int)
        self.build_physics_grid()

        # --- OPTIMISATION PRO : CACHING DE LA CARTE ---
        self.map_width_px = self.width_tiles * self.tile_size
        self.map_height_px = self.height_tiles * self.tile_size
        
        # On crée une surface géante pour contenir toute la carte (Mémoire VRAM)
        self.map_surface = pygame.Surface((self.map_width_px, self.map_height_px))
        self.map_surface.fill((34, 139, 34)) # Fond vert herbe par défaut
        self.render_map()

    def render_map(self):
        """Dessine toute la carte une seule fois au chargement du jeu !"""
        for layer_index, layer in enumerate(self.tmx_data.visible_layers):
            if isinstance(layer, pytmx.TiledTileLayer):
                for x, y, gid in layer:
                    if gid != 0:
                        image = self.tmx_data.get_tile_image(x, y, layer_index)
                        if image:
                            self.map_surface.blit(image, (x * self.tile_size, y * self.tile_size))

    def build_physics_grid(self):
        self.grid.fill(ID_GRASS) 
        for layer in self.tmx_data.visible_layers:
            if isinstance(layer, pytmx.TiledTileLayer):
                layer_name = layer.name.lower()
                physic_value = ID_GRASS
                if "road" in layer_name or "edge" in layer_name:
                    physic_value = ID_ASPHALT 
                elif "deco" in layer_name:
                    physic_value = ID_WALL 
                for x, y, gid in layer:
                    if gid != 0: 
                        self.grid[x, y] = physic_value

    def get_tile_type(self, x, y):
        grid_x = int(x // self.tile_size)
        grid_y = int(y // self.tile_size)
        if 0 <= grid_x < self.width_tiles and 0 <= grid_y < self.height_tiles:
            return self.grid[grid_x, grid_y]
        return ID_WALL

    def draw(self, surface, camera_x, camera_y, zoom=1.0):
        """Découpe la partie visible de la carte et la met à l'échelle (Zoom)"""
        screen_w = surface.get_width()
        screen_h = surface.get_height()
        
        view_w = int(screen_w / zoom)
        view_h = int(screen_h / zoom)
        
        src_x = max(0, int(camera_x))
        src_y = max(0, int(camera_y))
        src_w = min(view_w, self.map_width_px - src_x)
        src_h = min(view_h, self.map_height_px - src_y)
        
        # Sécurité pour ne pas crasher si on dézoome très loin en dehors de la map
        if src_w > 0 and src_h > 0 and src_x < self.map_width_px and src_y < self.map_height_px:
            sub_surface = self.map_surface.subsurface((src_x, src_y, src_w, src_h))
            scaled_surface = pygame.transform.scale(sub_surface, (int(src_w * zoom), int(src_h * zoom)))
            
            dest_x = int(-camera_x * zoom) if camera_x < 0 else 0
            dest_y = int(-camera_y * zoom) if camera_y < 0 else 0
            
            surface.blit(scaled_surface, (dest_x, dest_y))

    def get_spawn_point(self):
        for obj in self.tmx_data.objects:
            if obj.name == "Spawn":
                return obj.x, obj.y
        return 20 * self.tile_size, 11 * self.tile_size
    
    def get_checkpoints(self):
        checkpoints = []
        for obj in self.tmx_data.objects:
            if obj.name and obj.name.isdigit():
                rect = pygame.Rect(obj.x, obj.y, obj.width, obj.height)
                checkpoints.append((int(obj.name), rect))
        checkpoints.sort(key=lambda x: x[0])
        return [cp[1] for cp in checkpoints]