import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from simulation import IntersectionEnv
from agents import QLearningAgent

# Configuration esthétique pour les graphiques
sns.set_theme(style="darkgrid")

def train_agent():
    num_episodes = 500
    steps_per_episode = 100
    
    # Environnement configuré avec un trafic asymétrique modéré pour l'entraînement
    env = IntersectionEnv(lambda_n=4, lambda_s=4, lambda_e=2, lambda_w=2, flow_capacity=8)
    
    # Initialisation de l'agent Q-Learning
    q_agent = QLearningAgent(alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.99, epsilon_min=0.01)
    
    rewards_history = []
    
    print(f"Début de l'entraînement sur {num_episodes} épisodes...")
    
    for episode in range(num_episodes):
        state = env.reset()
        current_phase = 0
        total_reward = 0
        
        for step in range(steps_per_episode):
            action = q_agent.act(state, current_phase)
            
            if action == 1:
                next_phase = 1 - current_phase
            else:
                next_phase = current_phase
                
            next_state = env.step(next_phase)
            
            # Pénalité basée sur le cumul des véhicules en attente
            reward = -np.sum(next_state)
            total_reward += reward
            
            # Mise à jour de la table Q
            q_agent.learn(state, current_phase, action, reward, next_state, next_phase)
            
            state = next_state
            current_phase = next_phase
            
        # Diminution de l'exploration
        q_agent.decay_epsilon()
        rewards_history.append(total_reward)
        
        # Affichage du suivi
        if (episode + 1) % 50 == 0:
            print(f"Épisode {episode + 1:3d}/{num_episodes} | Réc. Totale : {total_reward:6d} | Epsilon : {q_agent.epsilon:.3f}")
            
    print("Entraînement terminé avec succès.")
    
    # 1. Sauvegarde de la table Q
    with open('q_table.pkl', 'wb') as f:
        pickle.dump(q_agent.q_table, f)
    print("-> Table Q sauvegardée dans 'q_table.pkl'.")
    
    # 2. Génération de la courbe d'apprentissage
    plt.figure(figsize=(10, 6))
    
    # Courbe brute (transparente)
    plt.plot(rewards_history, alpha=0.3, color='royalblue', label='Récompense par épisode')
    
    # Moyenne mobile pour lisser et mieux voir la tendance
    window = 20
    if len(rewards_history) >= window:
        moving_avg = np.convolve(rewards_history, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(rewards_history)), moving_avg, color='darkblue', linewidth=2, label=f'Moyenne mobile ({window})')
    
    plt.title('Courbe d\'apprentissage de l\'agent Q-Learning', fontsize=14, pad=15)
    plt.xlabel('Épisodes', fontsize=12)
    plt.ylabel('Récompense Cumulée (Pénalité)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    
    # Sauvegarde du graphique
    plt.savefig('convergence_plot.png', dpi=300)
    print("-> Graphique de convergence sauvegardé sous 'convergence_plot.png'.")

if __name__ == "__main__":
    train_agent()
