# Canicas Bolivianas RL 🔮

Entorno de **aprendizaje por refuerzo multiagente** inspirado en el juego de canicas boliviano.  
Dos agentes compiten en un tablero de tierra para capturar las bolitas del rival en el hoyo central.  
Implementado como entorno [Gymnasium](https://gymnasium.farama.org/) con renderizado pixel art en pygame.

---

## Contenido

```
canicas_rl/
├── marble_env.py        Entorno Gymnasium — 3 niveles, 2 agentes, turnos alternados
├── assets.py            Sprites generados por código (canicas de vidrio, tablero)
├── renderer.py          Renderizador pygame con HUD, animaciones y partículas
├── config.py            Hiperparámetros globales
├── base_agent.py        Clase abstracta base para todos los agentes
├── agent_qlearning.py   Q-Learning tabular (off-policy) — niveles 1–2
├── agent_sarsa.py       SARSA tabular (on-policy)       — niveles 1–2
├── dqn_agent.py         Deep Q-Network con self-play     — niveles 1–3
├── agent_a2c.py         Actor-Crítico (A2C) con GAE      — nivel 3
├── train.py             Loop de entrenamiento unificado
├── evaluate.py          Gráficas de entrenamiento y análisis de política
├── demo.py              Demo visual con agente entrenado
├── requirements.txt     Dependencias pip
├── checkpoints/         Pesos guardados (.npz y .pt)
├── plots/               Gráficas PNG generadas
└── logs/                Logs CSV de entrenamiento
```

---

## Instalación

```bash
git clone <repo>
cd canicas_rl
pip install -r requirements.txt
```

> **Python 3.10+** recomendado. PyTorch se instala sin GPU por defecto; para CUDA ver [pytorch.org](https://pytorch.org).

---

## Los 7 componentes RL

| Componente | Definición |
|---|---|
| **Agente** | Jugador activo en cada turno (A1 o A2). Turno alternado. |
| **Entorno** | Tablero N×N con hoyo central, bolitas y bordes. `MarbleEnv` |
| **Estado** | Vector de 26 floats: posiciones de canicas + bolitas + capturas, normalizados [0,1] |
| **Acción** | 24 discretas = 8 direcciones × 3 fuerzas |
| **Recompensa** | +5 capturar rival, −3 autogol, +2 expulsar rival, −2 perder propia, +10 ganar |
| **Política** | ε-greedy (tabular/DQN) · estocástica por softmax (A2C) |
| **Función de valor** | Q-table (tabular) · red Q(s,a) (DQN) · V(s) + π(a\|s) (A2C) |

---

## Niveles de dificultad

| Nivel | Grid | Bolitas | Obstáculos | Método recomendado |
|---|---|---|---|---|
| 1 | 10×10 | 5 por equipo | Sin obstáculos | Q-Learning · SARSA |
| 2 | 12×12 | 8 por equipo | 2 rocas fijas | DQN |
| 3 | 14×14 | 10 por equipo | Rocas móviles + viento | A2C |

---

## Entrenar un agente

```bash
# Q-Learning — nivel 1
python train.py --agent qlearn --level 1 --episodes 3000 --seed 42

# SARSA — nivel 1
python train.py --agent sarsa --level 1 --episodes 3000 --seed 42

# DQN con self-play — nivel 2
python train.py --agent dqn --level 2 --episodes 5000 --seed 42

# A2C — nivel 3
python train.py --agent a2c --level 3 --episodes 8000 --seed 42

# Con render en tiempo real (más lento)
python train.py --agent dqn --level 1 --episodes 1000 --render

# Continuar desde checkpoint
python train.py --agent dqn --level 2 --load checkpoints/dqn_ep1000_lvl2.pt
```

**Salidas automáticas:**
- `checkpoints/{agente}_best_lvl{N}.pt` — mejor checkpoint por win rate
- `checkpoints/{agente}_ep{N}_lvl{N}.pt` — checkpoint periódico
- `logs/training_{agente}_lvl{N}.csv` — log completo por episodio
- `plots/training_{agente}_lvl{N}.png` — curvas de aprendizaje

---

## Ver la demo

```bash
# Agente entrenado jugando solo
python demo.py --agent dqn --level 1 --load checkpoints/dqn_best_lvl1.pt

# Modo lento para observar cada decisión
python demo.py --agent dqn --level 1 --load checkpoints/dqn_best_lvl1.pt --slow

# Mostrar Q-values en el tablero
python demo.py --agent dqn --level 1 --load checkpoints/dqn_best_lvl1.pt --show-qvals

# Tú controlas A2 (WASD + QE + ZC para las 8 direcciones)
python demo.py --agent dqn --level 1 --load checkpoints/dqn_best_lvl1.pt --vs-human

# Sin checkpoint (agente aleatorio, útil para probar el entorno)
python demo.py --agent dqn --level 1
```

---

## Generar gráficas

```bash
# Curvas de entrenamiento desde CSV
python evaluate.py --log logs/training_dqn_lvl1.csv --agent dqn --level 1

# Mapa de calor Q-value sobre el tablero
python evaluate.py --heatmap --agent dqn --level 1 --load checkpoints/dqn_best_lvl1.pt

# Distribución de acciones del actor A2C (gráficas polares por fila)
python evaluate.py --action-dist --agent a2c --level 3 --load checkpoints/a2c_best_lvl3.pt

# Comparativa automática de todos los agentes entrenados en nivel 1
python evaluate.py --compare --level 1
```

---

## Self-play

El entrenamiento usa **self-play**: el agente A1 aprende mientras compite contra
una copia congelada de sí mismo (rival).

```
Episodio 1–499:    A1 entrena  vs  rival_v0 (pesos iniciales)
Episodio 500:      rival ← copia de A1  (actualización)
Episodio 500–999:  A1 entrena  vs  rival_v1
Episodio 1000:     rival ← copia de A1
...
```

Esto evita que el agente sobreajuste a un rival fijo y produce
estrategias más robustas y generalizables.

---

## Resultados esperados (nivel 1, 3000 episodios)

| Agente | Win rate final | Episodios hasta 50% WR | Tiempo aprox. |
|---|---|---|---|
| Q-Learning | ~55–65% | ~800 ep | 3–5 min |
| SARSA | ~52–62% | ~1000 ep | 3–5 min |
| DQN | ~65–80% | ~600 ep | 8–15 min |
| A2C | ~60–75% | ~700 ep | 10–18 min |

> Los tiempos son en CPU. Con GPU, DQN y A2C son 3–5× más rápidos.

---

## Estructura de archivos generados

```
checkpoints/
  dqn_best_lvl1.pt           mejor checkpoint DQN nivel 1
  dqn_ep500_lvl1.pt          checkpoint en episodio 500
  q-learning_best_lvl1.npz   mejor Q-table
  ...

logs/
  training_dqn_lvl1.csv      log por episodio (reward, win, epsilon, loss)
  training_q-learning_lvl1.csv
  ...

plots/
  training_dqn_lvl1.png          curvas de recompensa, win-rate, epsilon, loss
  agent_comparison_lvl1.png      comparativa Q-Learning vs SARSA vs DQN
  qheatmap_dqn_lvl1.png          mapa Q-value sobre el tablero
  action_dist_a2c_lvl3.png       distribución de acciones A2C por fila
```

---

## Diferencia entre Q-Learning y SARSA

Ambos usan una Q-table tabular, pero difieren en la actualización:

```
Q-Learning (off-policy):  Q(s,a) ← r + γ · max Q(s', ·)
SARSA (on-policy):        Q(s,a) ← r + γ · Q(s', a')
```

En el juego de canicas esto produce comportamientos distintos:
- **Q-Learning** aprende estrategias más agresivas (maximiza el mejor caso)
- **SARSA** es más conservador: evita acciones que podrían meter su propia bolita al hoyo

---

## Requisitos del sistema

- Python 3.10+
- pygame 2.6+
- gymnasium 1.3+
- numpy 1.26+
- torch 2.0+ (CPU o CUDA)
- matplotlib 3.8+

---

*Proyecto de Aprendizaje por Refuerzo — Canicas Bolivianas*  
*Inspirado en el juego tradicional de canicas jugado en Bolivia*
