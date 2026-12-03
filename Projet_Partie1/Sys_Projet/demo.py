import pygame
import sys
import numpy as np
import pickle
from simulation import IntersectionEnv
from agents import QLearningAgent

# ----------------- CONFIGURATION PYGAME -----------------
WIDTH, HEIGHT = 600, 600
FPS = 60
SIMULATION_STEP_MS = 600 # Un pas de simulation toutes les 600 ms

# Palette de Couleurs
COLOR_BG = (34, 139, 34)       # Vert forêt (herbe)
COLOR_ROAD = (80, 80, 80)      # Gris foncé (asphalte)
COLOR_LINE = (255, 255, 255)   # Blanc (lignes de séparation)
COLOR_RED_LIGHT = (220, 20, 60)
COLOR_GREEN_LIGHT = (50, 205, 50)
COLOR_CAR_NS = (65, 105, 225)  # Bleu royal (voitures Nord/Sud)
COLOR_CAR_EW = (255, 165, 0)   # Orange (voitures Est/Ouest)

def draw_intersection(screen):
    """Dessine le décor de base : fond, routes et lignes."""
    screen.fill(COLOR_BG)
    
    # Route verticale (Nord/Sud)
    pygame.draw.rect(screen, COLOR_ROAD, (250, 0, 100, HEIGHT))
    # Route horizontale (Est/Ouest)
    pygame.draw.rect(screen, COLOR_ROAD, (0, 250, WIDTH, 100))
    
    # Lignes de séparation verticales (en pointillés)
    for y in range(0, HEIGHT, 40):
        if not (250 < y < 350): # Ne pas dessiner au milieu du carrefour
            pygame.draw.rect(screen, COLOR_LINE, (298, y, 4, 20))
            
    # Lignes de séparation horizontales (en pointillés)
    for x in range(0, WIDTH, 40):
        if not (250 < x < 350):
            pygame.draw.rect(screen, COLOR_LINE, (x, 298, 20, 4))
            
def draw_traffic_lights(screen, current_phase):
    """Affiche l'état des 4 feux de signalisation aux coins du carrefour."""
    light_size = 14
    
    # Positions des feux (x, y)
    pos_n = (230, 230) # Feu en haut à gauche (pour les véhicules venant du Nord)
    pos_s = (370, 370) # Feu en bas à droite (venant du Sud)
    pos_e = (370, 230) # Feu en haut à droite (venant de l'Est)
    pos_w = (230, 370) # Feu en bas à gauche (venant de l'Ouest)
    
    # Couleurs selon la phase courante
    if current_phase == 0: # Nord/Sud passe
        color_ns = COLOR_GREEN_LIGHT
        color_ew = COLOR_RED_LIGHT
    else:                  # Est/Ouest passe
        color_ns = COLOR_RED_LIGHT
        color_ew = COLOR_GREEN_LIGHT
        
    # Dessin des feux
    for pos in [pos_n, pos_s]:
        pygame.draw.circle(screen, color_ns, pos, light_size)
        pygame.draw.circle(screen, (0, 0, 0), pos, light_size, 2) # Contour noir
        
    for pos in [pos_e, pos_w]:
        pygame.draw.circle(screen, color_ew, pos, light_size)
        pygame.draw.circle(screen, (0, 0, 0), pos, light_size, 2)

def draw_vehicles(screen, queues):
    """Dessine les véhicules en attente sous forme de petits rectangles empilés."""
    # Dimensions des voitures selon leur orientation
    car_w_v, car_h_v = 20, 30 # Voitures verticales (Nord/Sud)
    car_w_h, car_h_h = 30, 20 # Voitures horizontales (Est/Ouest)
    gap = 35 # Espacement entre les voitures
    
    # queues = [Nord, Sud, Est, Ouest]
    
    # 0: File Nord (venant du haut, descendent vers le Sud, voie de droite x=315)
    for i in range(queues[0]):
        x, y = 315, 250 - 35 - (i * gap)
        if y > -car_h_v: # Afficher uniquement si visible
            pygame.draw.rect(screen, COLOR_CAR_NS, (x, y, car_w_v, car_h_v), border_radius=4)
            
    # 1: File Sud (venant du bas, montent vers le Nord, voie de droite x=265)
    for i in range(queues[1]):
        x, y = 265, 350 + 5 + (i * gap)
        if y < HEIGHT:
            pygame.draw.rect(screen, COLOR_CAR_NS, (x, y, car_w_v, car_h_v), border_radius=4)
            
    # 2: File Est (venant de la droite, vont vers l'Ouest, voie du haut y=265)
    for i in range(queues[2]):
        x, y = 350 + 5 + (i * gap), 265
        if x < WIDTH:
            pygame.draw.rect(screen, COLOR_CAR_EW, (x, y, car_w_h, car_h_h), border_radius=4)
            
    # 3: File Ouest (venant de la gauche, vont vers l'Est, voie du bas y=315)
    for i in range(queues[3]):
        x, y = 250 - 35 - (i * gap), 315
        if x > -car_w_h:
            pygame.draw.rect(screen, COLOR_CAR_EW, (x, y, car_w_h, car_h_h), border_radius=4)

def main():
    # 1. Initialisation de Pygame
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("IAD & SMA - Simulation Q-Learning Temps Réel")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 22, bold=True)
    
    # 2. Préparation de l'environnement
    # On met un trafic asymétrique fort (beaucoup de N/S, peu de E/O)
    env = IntersectionEnv(lambda_n=0.6, lambda_s=0.6, lambda_e=0.1, lambda_w=0.1, flow_capacity=8)
    state = env.reset()
    current_phase = 0
    
    # 3. Chargement de l'agent intelligent
    q_agent = QLearningAgent()
    q_agent.epsilon = 0.0 # Mode exploitation pure pour la démo
    
    try:
        with open('q_table.pkl', 'rb') as f:
            q_agent.q_table = pickle.load(f)
        print("-> Table Q chargée. Lancement de l'interface graphique...")
    except FileNotFoundError:
        print("\n[ERREUR] Fichier 'q_table.pkl' introuvable.")
        print("Veuillez d'abord lancer 'python train.py' pour générer l'IA.")
        pygame.quit()
        sys.exit()
        
    # Variables de chronométrage
    last_step_time = pygame.time.get_ticks()
    
    # 4. Boucle principale de l'interface
    running = True
    while running:
        current_time = pygame.time.get_ticks()
        
        # Gestion des événements (fermeture de la fenêtre)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                
        # Exécution d'un pas d'IA tous les SIMULATION_STEP_MS
        if current_time - last_step_time >= SIMULATION_STEP_MS:
            # L'agent décide de son action
            action = q_agent.act(state, current_phase)
            
            # Application du changement de feu si demandé
            if action == 1:
                current_phase = 1 - current_phase
                
            # Avancée de la simulation physique
            state = env.step(current_phase)
            
            last_step_time = current_time
            
        # Rendu Visuel
        draw_intersection(screen)
        draw_traffic_lights(screen, current_phase)
        draw_vehicles(screen, state)
        
        # Affichage des statistiques textuelles en haut à gauche
        phase_str = "NORD / SUD" if current_phase == 0 else "EST / OUEST"
        text_phase = font.render(f"FEU VERT : {phase_str}", True, (255, 255, 255))
        
        total_veh = np.sum(state)
        color_veh = (255, 100, 100) if total_veh > 15 else (255, 255, 255)
        text_veh = font.render(f"Véhicules bloqués : {total_veh}", True, color_veh)
        
        # Petit fond semi-transparent pour le texte
        overlay = pygame.Surface((250, 70))
        overlay.set_alpha(150)
        overlay.fill((0, 0, 0))
        screen.blit(overlay, (5, 5))
        
        screen.blit(text_phase, (15, 10))
        screen.blit(text_veh, (15, 40))
        
        # Actualisation de l'écran (60 FPS max)
        pygame.display.flip()
        clock.tick(FPS)
        
    # Nettoyage et sortie
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
