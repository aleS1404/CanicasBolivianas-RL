"""
agent_qlearning.py  —  Canicas Bolivianas RL
Agente Q-Learning tabular (off-policy).

El espacio de observación continuo se discretiza en bins para crear
una Q-table manejable. Funciona bien en niveles 1 y 2.

Discretización:
  Cada valor del vector de observación [0,1] se mapea a N_BINS bins.
  Para obs_size=26 con N_BINS=5 → 5^26 estados teóricos (muy grande),
  pero en la práctica solo se visitan unos pocos miles, por lo que
  usamos un defaultdict en lugar de una array densa.

Método de actualización (off-policy):
  Q(s,a) ← Q(s,a) + α [r + γ·max_a' Q(s',a') - Q(s,a)]
"""

import numpy as np
import os
from collections import defaultdict
from typing import Optional, Dict, Tuple

from base_agent import BaseAgent, Transition
from config import CFG


N_BINS = 5   # bins por dimensión de observación


def _discretize(obs: np.ndarray, n_bins: int = N_BINS) -> tuple:
    """
    Convierte el vector de observación continua [0,1]^d
    en una tupla de ints (estado discreto).
    Valores negativos (bolita capturada = -1/N) se mapean al bin 0.
    """
    bins  = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]   # n_bins-1 bordes
    disc  = np.digitize(np.clip(obs, 0.0, 1.0), bins)   # int en [0, n_bins-1]
    return tuple(disc.tolist())


class QLearningAgent(BaseAgent):
    """
    Agente Q-Learning tabular para Canicas Bolivianas.

    Parámetros:
        obs_size   : dimensión del vector de observación
        n_actions  : 24 (8 dirs × 3 fuerzas)
        alpha      : tasa de aprendizaje
        gamma      : factor de descuento
        n_bins     : granularidad de la discretización
    """

    def __init__(self,
                 obs_size:  int,
                 n_actions: int   = 24,
                 alpha:     float = None,
                 gamma:     float = None,
                 n_bins:    int   = N_BINS):
        super().__init__(obs_size, n_actions, name="Q-Learning")

        self.alpha  = alpha or CFG["ql_alpha"]
        self.gamma  = gamma or CFG["ql_gamma"]
        self.n_bins = n_bins

        # Q-table como defaultdict → solo se almacenan estados visitados
        # Q[estado_discreto][accion] = valor Q
        self._Q: Dict[tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float32)
        )

        # Epsilon con parámetros de Q-learning
        self.epsilon       = CFG["ql_epsilon_start"]
        self.epsilon_min   = CFG["ql_epsilon_min"]
        self.epsilon_decay = CFG["ql_epsilon_decay"]

        # Métricas de entrenamiento
        self._last_loss:   float = 0.0
        self._updates:     int   = 0
        self._states_seen: int   = 0

    # ── Interfaz BaseAgent ─────────────────────────────────────────────────

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """ε-greedy sobre la Q-table discretizada."""
        state   = _discretize(obs, self.n_bins)
        q_vals  = self._Q[state]
        action  = self._epsilon_greedy(q_vals, greedy=greedy)
        self._total_steps += 1
        return action

    def learn(self, transition: Transition) -> Optional[float]:
        """
        Actualización Q-Learning off-policy:
          Q(s,a) ← Q(s,a) + α [r + γ·max Q(s',·) - Q(s,a)]
        """
        s  = _discretize(transition.obs,      self.n_bins)
        s_ = _discretize(transition.next_obs, self.n_bins)
        a  = transition.action
        r  = transition.reward

        # Tracking de estados únicos
        if s not in self._Q or np.all(self._Q[s] == 0):
            self._states_seen += 1

        q_sa     = self._Q[s][a]
        max_q_s_ = 0.0 if transition.done else np.max(self._Q[s_])
        target   = r + self.gamma * max_q_s_
        td_error = target - q_sa

        self._Q[s][a] += self.alpha * td_error
        self._last_loss = float(td_error ** 2)
        self._updates  += 1
        self._episode_reward += r

        return self._last_loss

    def save(self, path: str = "") -> None:
        """
        Guarda la Q-table como archivo .npz con dos arrays:
          keys   : lista de estados discretos (como array 2D)
          values : matriz de valores Q (n_estados × n_actions)
        """
        if not path:
            path = self.checkpoint_path("qtable") + ".npz"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        states = list(self._Q.keys())
        if not states:
            print(f"[{self.name}] Q-table vacía, nada que guardar.")
            return

        keys   = np.array(states,                  dtype=np.int32)
        values = np.array([self._Q[s] for s in states], dtype=np.float32)
        np.savez_compressed(path, keys=keys, values=values,
                            epsilon=np.array([self.epsilon]))
        print(f"[{self.name}] Guardado: {path}  "
              f"({len(states)} estados, ε={self.epsilon:.3f})")

    def load(self, path: str) -> None:
        """Carga la Q-table desde .npz."""
        data   = np.load(path, allow_pickle=False)
        keys   = data["keys"]
        values = data["values"]
        self._Q = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float32)
        )
        for k, v in zip(keys, values):
            self._Q[tuple(k.tolist())] = v.copy()
        if "epsilon" in data:
            self.epsilon = float(data["epsilon"][0])
        self._states_seen = len(keys)
        print(f"[{self.name}] Cargado: {path}  "
              f"({len(keys)} estados, ε={self.epsilon:.3f})")

    # ── Utilidades extra ───────────────────────────────────────────────────

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """Retorna los valores Q para el estado actual (para debug/heatmap)."""
        return self._Q[_discretize(obs, self.n_bins)].copy()

    def best_action(self, obs: np.ndarray) -> int:
        """Acción greedy pura (sin exploración)."""
        return self.act(obs, greedy=True)

    @property
    def table_size(self) -> int:
        """Número de estados únicos en la Q-table."""
        return len(self._Q)

    @property
    def stats(self):
        base = super().stats
        base.update({
            "table_size":   self.table_size,
            "states_seen":  self._states_seen,
            "updates":      self._updates,
            "last_td_err":  round(self._last_loss ** 0.5, 4),
        })
        return base
