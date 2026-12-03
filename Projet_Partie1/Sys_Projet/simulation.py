import numpy as np

class IntersectionEnv:
    """
    Environnement simulant un carrefour à 4 branches (Nord, Sud, Est, Ouest).
    """
    def __init__(self, lambda_n=2.0, lambda_s=2.0, lambda_e=1.5, lambda_w=1.5, flow_capacity=5):
        """
        Initialise l'environnement de l'intersection.
        
        Args:
            lambda_n (float): Taux d'arrivée (Poisson) pour la branche Nord.
            lambda_s (float): Taux d'arrivée (Poisson) pour la branche Sud.
            lambda_e (float): Taux d'arrivée (Poisson) pour la branche Est.
            lambda_w (float): Taux d'arrivée (Poisson) pour la branche Ouest.
            flow_capacity (int): Nombre maximum de véhicules pouvant s'écouler pendant un feu vert.
        """
        # Paramètres lambda pour chaque direction [Nord, Sud, Est, Ouest]
        self.lambdas = np.array([lambda_n, lambda_s, lambda_e, lambda_w])
        self.flow_capacity = flow_capacity
        
        # État interne : nombre de véhicules dans les files d'attente [Nord, Sud, Est, Ouest]
        self.queues = np.zeros(4, dtype=int)
        
    def reset(self):
        """
        Réinitialise l'environnement à son état initial (files vides).
        
        Returns:
            np.ndarray: L'état initial des files d'attente.
        """
        self.queues = np.zeros(4, dtype=int)
        return self.queues.copy()
        
    def step(self, action):
        """
        Exécute un pas de temps (une étape) de simulation du carrefour.
        
        Args:
            action (int): Décision du contrôleur de feux.
                          0 = Feu vert pour l'axe Nord/Sud.
                          1 = Feu vert pour l'axe Est/Ouest.
                          
        Returns:
            np.ndarray: Le nouvel état des files d'attente après les arrivées et départs.
        """
        # 1. Modélisation des arrivées : génération via un processus de Poisson
        arrivals = np.random.poisson(self.lambdas)
        self.queues += arrivals
        
        # 2. Modélisation de l'écoulement du trafic selon l'action
        if action == 0:
            # Axe Nord/Sud au vert
            self.queues[0] = max(0, self.queues[0] - self.flow_capacity) # Nord
            self.queues[1] = max(0, self.queues[1] - self.flow_capacity) # Sud
        elif action == 1:
            # Axe Est/Ouest au vert
            self.queues[2] = max(0, self.queues[2] - self.flow_capacity) # Est
            self.queues[3] = max(0, self.queues[3] - self.flow_capacity) # Ouest
        else:
            raise ValueError("Action invalide. Utilisez 0 (N/S) ou 1 (E/O).")
            
        return self.queues.copy()

if __name__ == "__main__":
    # Test rapide de validation de l'environnement
    env = IntersectionEnv(lambda_n=3, lambda_s=3, lambda_e=2, lambda_w=2, flow_capacity=6)
    obs = env.reset()
    
    print(f"État initial (N, S, E, O) : {obs}")
    
    for i in range(1, 11):
        # Agent simpliste : alternance des feux à chaque étape
        action = i % 2
        obs = env.step(action)
        
        phase = "Nord/Sud" if action == 0 else "Est/Ouest"
        print(f"Étape {i:02d} | Vert: {phase:<10} | Files d'attente: {obs}")
