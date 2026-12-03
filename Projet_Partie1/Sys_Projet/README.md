# Projet IAD & SMA - Gestion Intelligente du Trafic Urbain

## Contexte du Projet
Ce projet s'inscrit dans le cadre du module IAD & SMA et vise à concevoir un agent intelligent capable d'optimiser la gestion des feux de circulation dans un carrefour urbain à 4 branches (Nord, Sud, Est, Ouest). 

L'objectif principal est de réduire les temps d'attente globaux et la congestion en utilisant l'apprentissage par renforcement (Reinforcement Learning), et plus spécifiquement l'algorithme Q-Learning tabulaire. Le projet compare les performances de cet agent intelligent adaptatif avec une politique de contrôle temporelle rigide à durée fixe (Baseline).

## Installation

1. Assurez-vous d'avoir Python 3.8+ installé sur votre machine.
2. Il est fortement recommandé d'utiliser un environnement virtuel (venv ou conda).
3. Installez les dépendances requises à l'aide du fichier `requirements.txt` :

```bash
pip install -r requirements.txt
```

## Structure du Projet
- `simulation.py` : L'environnement de simulation du carrefour, implémentant un processus de Poisson pour le trafic et modélisant l'état du MDP.
- `agents.py` : Implémentation complète 'from scratch' des agents de contrôle (`BaselineAgent` et `QLearningAgent`).
- `train.py` : Script d'entraînement de l'agent Q-Learning (sur 500 épisodes par défaut).
- `evaluate.py` : Script de test confrontant le Q-Learning avec la politique fixe sur des scénarios équilibrés et asymétriques.

## Exécution

### 1. Entraînement du modèle Q-Learning
Pour entraîner l'agent intelligent, générer la table d'apprentissage (`q_table.pkl`) et obtenir la courbe de convergence lissée (`convergence_plot.png`), exécutez la commande suivante :
```bash
python train.py
```

### 2. Évaluation et Benchmarks
Une fois la table Q générée, vous pouvez évaluer et comparer les deux agents sur deux scénarios (trafic symétrique et asymétrique). Ce script générera automatiquement le graphique de comparaison `comparaison_scenarios.png` :
```bash
python evaluate.py
```
