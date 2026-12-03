import numpy as np
from simulation import IntersectionEnv

class BaselineAgent:
    """
    Agent de base (baseline) qui contrôle les feux de circulation avec une politique à durée fixe.
    Il alterne périodiquement entre les phases Nord/Sud et Est/Ouest.
    """
    def __init__(self, phase_duration=10):
        """
        Initialise l'agent.
        
        Args:
            phase_duration (int): Nombre de pas de temps pour lesquels chaque phase (feu vert) est maintenue.
        """
        self.phase_duration = phase_duration
        self.current_step = 0
        
    def act(self, state=None):
        """
        Sélectionne l'action à effectuer. Pour cette politique fixe, la décision est
        purement temporelle et ne dépend pas de l'état actuel des files d'attente.
        
        Args:
            state (np.ndarray, optionnel): L'état courant de l'environnement (non utilisé ici).
            
        Returns:
            int: L'action choisie (0 pour feu vert N/S, 1 pour feu vert E/O).
        """
        # Le cycle alterne entre 0 et 1 tous les `phase_duration` pas de temps.
        action = (self.current_step // self.phase_duration) % 2
        
        self.current_step += 1
        return action
        
    def reset(self):
        """
        Réinitialise le compteur de pas de temps de l'agent.
        """
        self.current_step = 0

class QLearningAgent:
    """
    Agent utilisant l'apprentissage par renforcement (Q-Learning) pour contrôler le feu.
    """
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.99, epsilon_min=0.01):
        """
        Initialise les hyperparamètres de l'agent Q-Learning.
        """
        self.alpha = alpha                 # Taux d'apprentissage
        self.gamma = gamma                 # Facteur de dépréciation (discount factor)
        self.epsilon = epsilon             # Taux d'exploration initial
        self.epsilon_decay = epsilon_decay # Taux de décroissance de l'exploration
        self.epsilon_min = epsilon_min     # Taux d'exploration minimum
        
        # Table Q stockée sous forme de dictionnaire : Q[(état, action)] = valeur
        self.q_table = {}
        
        # Espace d'actions : 0 = Maintenir la phase, 1 = Changer de phase
        self.actions = [0, 1]
        
    def discretize_state(self, queues, current_phase):
        """
        Discrétise l'espace continu des files d'attente pour limiter la taille de la table Q.
        Catégories : 0 (0), 1 (1-2), 2 (3-4), 3 (5+)
        """
        discrete_queues = []
        for q in queues:
            if q == 0:
                discrete_queues.append(0)
            elif q <= 2:
                discrete_queues.append(1)
            elif q <= 4:
                discrete_queues.append(2)
            else:
                discrete_queues.append(3)
                
        # L'état retourné est un tuple contenant les files discrétisées ET la phase courante
        return tuple(discrete_queues) + (current_phase,)

    def get_q_value(self, state, action):
        """
        Récupère la valeur Q pour un état et une action donnés.
        Retourne 0.0 si la paire (état, action) n'est pas encore dans la table.
        """
        return self.q_table.get((state, action), 0.0)

    def act(self, state, current_phase):
        """
        Sélectionne une action selon la politique epsilon-greedy.
        """
        discrete_state = self.discretize_state(state, current_phase)
        
        # Exploration aléatoire
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
            
        # Exploitation (choix de la meilleure action connue)
        q_values = [self.get_q_value(discrete_state, a) for a in self.actions]
        max_q = max(q_values)
        
        # S'il y a des ex-aequo, on choisit au hasard parmi les meilleurs
        best_actions = [a for a, q in zip(self.actions, q_values) if q == max_q]
        return np.random.choice(best_actions)
        
    def learn(self, state, current_phase, action, reward, next_state, next_phase):
        """
        Met à jour la table Q en utilisant l'équation de Bellman.
        """
        s = self.discretize_state(state, current_phase)
        s_next = self.discretize_state(next_state, next_phase)
        
        # Récupération des valeurs Q
        q_current = self.get_q_value(s, action)
        max_q_next = max([self.get_q_value(s_next, a) for a in self.actions])
        
        # Équation de mise à jour (Bellman)
        new_q = q_current + self.alpha * (reward + self.gamma * max_q_next - q_current)
        
        # Enregistrement dans la table
        self.q_table[(s, action)] = new_q
        
    def decay_epsilon(self):
        """
        Réduit progressivement la probabilité d'exploration epsilon.
        """
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            self.epsilon = max(self.epsilon_min, self.epsilon)

if __name__ == "__main__":
    # Paramètres d'apprentissage et de simulation
    num_episodes = 500
    steps_per_episode = 100
    
    # Création de l'environnement avec un trafic asymétrique
    env = IntersectionEnv(lambda_n=4, lambda_s=4, lambda_e=2, lambda_w=2, flow_capacity=8)
    
    # --- 1. PHASE D'ENTRAÎNEMENT DU Q-LEARNING ---
    print(f"Début de l'entraînement de l'agent Q-Learning sur {num_episodes} épisodes...")
    q_agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.99, epsilon_min=0.01)
    
    for episode in range(num_episodes):
        state = env.reset()
        current_phase = 0 # Par défaut, on commence avec le feu Nord/Sud (0)
        total_reward = 0
        
        for step in range(steps_per_episode):
            # Sélection de l'action (0: Maintenir, 1: Changer)
            action = q_agent.act(state, current_phase)
            
            # Interprétation de l'action en termes de phase
            if action == 1:
                next_phase = 1 - current_phase # Bascule entre 0 et 1
            else:
                next_phase = current_phase
                
            # Exécution de l'étape dans l'environnement
            next_state = env.step(next_phase)
            
            # Fonction de récompense : on pénalise la congestion totale
            reward = -np.sum(next_state)
            total_reward += reward
            
            # Mise à jour de la table Q
            q_agent.learn(state, current_phase, action, reward, next_state, next_phase)
            
            # Préparation de l'itération suivante
            state = next_state
            current_phase = next_phase
            
        # Décroissance de l'exploration à la fin de chaque épisode
        q_agent.decay_epsilon()
        
        # Affichage du suivi tous les 100 épisodes
        if (episode + 1) % 100 == 0:
            print(f"Épisode {episode + 1}/{num_episodes} | Récompense totale : {total_reward} | Epsilon : {q_agent.epsilon:.3f} | Taille Table Q : {len(q_agent.q_table)}")
            
    print("Entraînement terminé.\n")
    
    # --- 2. PHASE DE TEST ET COMPARAISON ---
    print("=" * 60)
    print(" COMPARAISON DES PERFORMANCES (SUR 100 PAS DE TEMPS) ")
    print("=" * 60)
    
    # Test avec l'agent Q-Learning (Exploitation pure)
    np.random.seed(42) # Graine fixée pour garantir des arrivées identiques
    q_agent.epsilon = 0.0 # Désactivation de l'exploration
    
    state_q = env.reset()
    current_phase_q = 0
    total_vehicles_q = 0
    
    for step in range(steps_per_episode):
        action_q = q_agent.act(state_q, current_phase_q)
        if action_q == 1:
            current_phase_q = 1 - current_phase_q
            
        state_q = env.step(current_phase_q)
        total_vehicles_q += np.sum(state_q)
        
    print(f"-> Q-Learning Agent | Cumul des véhicules en attente : {total_vehicles_q}")
    
    # Test avec l'agent Baseline (Cycle fixe de 10 étapes)
    np.random.seed(42) # Même graine pour affronter exactement le même trafic
    baseline_agent = BaselineAgent(phase_duration=10)
    
    state_b = env.reset()
    total_vehicles_b = 0
    
    for step in range(steps_per_episode):
        action_b = baseline_agent.act(state_b)
        state_b = env.step(action_b)
        total_vehicles_b += np.sum(state_b)
        
    print(f"-> Baseline Agent   | Cumul des véhicules en attente : {total_vehicles_b}")
    print("=" * 60)
