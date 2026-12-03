# Intelligent Urban Traffic Signal Control (Q-Learning & Multi-Agent Simulation)

A Reinforcement Learning & Multi-Agent Systems (**IAD & SMA**) project that optimizes traffic light control at a 4-way urban intersection (North, South, East, West) using tabular **Q-Learning** compared against a fixed-cycle **Baseline** controller.

---

## 🎯 Objectives

- Model a 4-branch urban intersection as a Markov Decision Process (MDP) with Poisson traffic arrivals (`simulation.py`).
- Implement `BaselineAgent` and `QLearningAgent` from scratch (`agents.py`).
- Train the adaptive agent over 500 episodes (`train.py`) and benchmark it on balanced and asymmetric traffic scenarios (`evaluate.py`).
- Visualize live intersection control via an interactive **Pygame** simulation (`demo.py`).

---

## ✨ Features

- **Poisson Traffic Environment** (`simulation.py`): Simulates dynamic vehicle queues across 4 directions.
- **Tabular Q-Learning Controller** (`agents.py`): Learns adaptive green-light phase switching to minimize waiting times and congestion (`q_table.pkl` pre-trained artifact included).
- **Comparative Benchmarks** (`evaluate.py`): Evaluates Q-Learning vs. fixed-duration policy on symmetric and asymmetric traffic loads.
- **Interactive Visualization** (`demo.py`): Real-time Pygame visualization of traffic flow and signal states.
- **Academic Report**: `Projet_Partie1/Rapport_Partie1.pdf`.

---

## 🛠️ Technologies & Tools

- **Language**: Python 3.8+
- **Libraries**: `numpy`, `pandas`, `matplotlib`, `seaborn`, `pygame`

---

## ⚙️ Installation & Execution

1. **Navigate to the simulation directory**:
   ```bash
   cd Projet_Partie1/Sys_Projet
   ```

2. **Create a virtual environment & install dependencies**:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Run training, evaluation, or interactive demo**:
   ```bash
   # Train the Q-Learning agent (generates q_table.pkl & convergence_plot.png)
   python train.py

   # Benchmark Q-Learning vs Baseline (generates comparaison_scenarios.png)
   python evaluate.py

   # Launch interactive Pygame traffic simulation
   python demo.py
   ```

---

## 📊 Results Preview

![Convergence Plot](Projet_Partie1/Sys_Projet/convergence_plot.png)

![Scenario Comparison](Projet_Partie1/Sys_Projet/comparaison_scenarios.png)
