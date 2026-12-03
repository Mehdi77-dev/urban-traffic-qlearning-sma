import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from simulation import IntersectionEnv
from agents import QLearningAgent, BaselineAgent

sns.set_theme(style="whitegrid")

def evaluate_scenario(env, q_table, num_steps=200):
    """
    Évalue les deux agents sur un environnement donné et retourne les scores.
    """
    # --- 1. Agent Baseline ---
    baseline_agent = BaselineAgent(phase_duration=10)
    np.random.seed(42) # Fixer la graine pour une comparaison équitable
    state_b = env.reset()
    total_vehicles_b = 0
    
    for step in range(num_steps):
        action_b = baseline_agent.act(state_b)
        state_b = env.step(action_b)
        total_vehicles_b += np.sum(state_b)
        
    # --- 2. Agent Q-Learning ---
    q_agent = QLearningAgent()
    q_agent.q_table = q_table # Charger la table Q entraînée
    q_agent.epsilon = 0.0     # Exploitation pure (pas d'exploration)
    
    np.random.seed(42) # Même graine que la baseline
    state_q = env.reset()
    current_phase_q = 0
    total_vehicles_q = 0
    
    for step in range(num_steps):
        action_q = q_agent.act(state_q, current_phase_q)
        if action_q == 1:
            current_phase_q = 1 - current_phase_q
        state_q = env.step(current_phase_q)
        total_vehicles_q += np.sum(state_q)
        
    return total_vehicles_b, total_vehicles_q

def main():
    # 1. Chargement de la table Q
    try:
        with open('q_table.pkl', 'rb') as f:
            q_table = pickle.load(f)
        print("Table Q chargée avec succès.")
    except FileNotFoundError:
        print("ERREUR : Fichier 'q_table.pkl' introuvable.")
        print("Veuillez exécuter 'python train.py' d'abord pour générer le modèle.")
        return

    # 2. Configuration des scénarios
    # Scénario 1 : Trafic équilibré
    env_balanced = IntersectionEnv(lambda_n=0.3, lambda_s=0.3, lambda_e=0.3, lambda_w=0.3, flow_capacity=8)
    
    # Scénario 2 : Trafic asymétrique (forte charge Nord/Sud)
    env_asymmetric = IntersectionEnv(lambda_n=0.6, lambda_s=0.6, lambda_e=0.1, lambda_w=0.1, flow_capacity=8)
    
    # 3. Évaluation
    print("\nÉvaluation en cours sur 200 pas de temps...")
    res_base_bal, res_q_bal = evaluate_scenario(env_balanced, q_table)
    res_base_asym, res_q_asym = evaluate_scenario(env_asymmetric, q_table)
    
    print("\n=== RÉSULTATS (Cumul des véhicules en attente) ===")
    print(f"Scénario 1 (Équilibré)  : Baseline = {res_base_bal:5d} | Q-Learning = {res_q_bal:5d}")
    print(f"Scénario 2 (Asymétrique): Baseline = {res_base_asym:5d} | Q-Learning = {res_q_asym:5d}")
    
    # 4. Génération du graphique comparatif
    labels = ['Scénario 1\n(Équilibré)', 'Scénario 2\n(Asymétrique)']
    baseline_scores = [res_base_bal, res_base_asym]
    qlearning_scores = [res_q_bal, res_q_asym]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Barres pour chaque agent
    rects1 = ax.bar(x - width/2, baseline_scores, width, label='Agent Fixe (Baseline)', color='#e74c3c')
    rects2 = ax.bar(x + width/2, qlearning_scores, width, label='Agent Q-Learning', color='#2ecc71')
    
    # Personnalisation
    ax.set_ylabel('Cumul total des véhicules en attente', fontsize=12)
    ax.set_title('Comparaison de Performance : Q-Learning vs Politique Fixe', fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=11)
    
    # Affichage des valeurs exactes au-dessus des barres
    ax.bar_label(rects1, padding=3, fmt='%d', fontsize=10)
    ax.bar_label(rects2, padding=3, fmt='%d', fontsize=10)
    
    fig.tight_layout()
    plt.savefig('comparaison_scenarios.png', dpi=300)
    print("\n-> Graphique comparatif sauvegardé sous 'comparaison_scenarios.png'.")

if __name__ == "__main__":
    main()
