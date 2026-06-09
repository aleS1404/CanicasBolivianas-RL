"""
agent_sarsa.py  —  Canicas Bolivianas RL
Agente SARSA tabular (on-policy).

A diferencia de Q-Learning, SARSA actualiza con la acción REAL tomada
en s', no con el máximo teórico. Esto lo hace más conservador ante riesgo:
evita acciones que podrían llevar a estados peligrosos aunque tengan
alta recompensa máxima esperada.

Método de actualización (on-policy):
  Q(s,a) ← Q(s,a) + α [r + γ·Q(s', a') - Q(s,a)]
  donde a' es la acción REAL que se tomará en s' (no el max).

Diferencia clave vs Q-Learning en canicas:
  Q-Learning aprenderá a disparar hacia el hoyo aunque a veces
  meta su propia bolita (riesgo alto). SARSA será más cauteloso.
"""

import numpy as np
import os
from collections import defaultdict
from typing import Optional, Dict, Tuple

from base_agent import BaseAgent, Transition
from config import CFG

N_BINS = 5


def _discretize(obs: np.ndarray, n_bins: int = N_BINS) -> tuple:
    bins = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    disc = np.digitize(np.clip(obs, 0.0, 1.0), bins)
    return tuple(disc.tolist())


class SARSAAgent(BaseAgent):
    """
    Agente SARSA tabular on-policy para Canicas Bolivianas.

    Guarda la acción del siguiente estado (a') para la actualización
    on-policy correcta. Esto requiere que learn() se llame con la
    transición completa Y la acción futura.

    En la práctica, train.py llama:
        1. a = agent.act(obs)
        2. obs_, r, done, _ = env.step(a)
        3. a_ = agent.act(obs_)          ← acción REAL siguiente
        4. agent.learn_sarsa(obs, a, r, obs_, a_, done)
    """

    def __init__(self,
                 obs_size:  int,
                 n_actions: int   = 24,
                 alpha:     float = None,
                 gamma:     float = None,
                 n_bins:    int   = N_BINS):
        super().__init__(obs_size, n_actions, name="SARSA")

        self.alpha  = alpha or CFG["ql_alpha"]
        self.gamma  = gamma or CFG["ql_gamma"]
        self.n_bins = n_bins

        self._Q: Dict[tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float32)
        )

        self.epsilon       = CFG["ql_epsilon_start"]
        self.epsilon_min   = CFG["ql_epsilon_min"]
        self.epsilon_decay = CFG["ql_epsilon_decay"]

        # SARSA necesita recordar la acción tomada en el paso anterior
        self._prev_obs:    Optional[np.ndarray] = None
        self._prev_action: Optional[int]        = None

        self._last_loss:   float = 0.0
        self._updates:     int   = 0
        self._states_seen: int   = 0

    # ── Interfaz BaseAgent ─────────────────────────────────────────────────

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """ε-greedy. También guarda (obs, acción) para la actualización."""
        state  = _discretize(obs, self.n_bins)
        q_vals = self._Q[state]
        action = self._epsilon_greedy(q_vals, greedy=greedy)
        self._total_steps += 1

        # Guardar para learn() si viene con solo Transition
        self._prev_obs    = obs
        self._prev_action = action
        return action

    def learn(self, transition: Transition) -> Optional[float]:
        """
        Versión compatible con la interfaz BaseAgent.
        Usa el máximo de Q(s') como aproximación cuando no se tiene a'.
        Para SARSA correcto, usar learn_sarsa() desde train.py.
        """
        return self.learn_sarsa(
            obs      = transition.obs,
            action   = transition.action,
            reward   = transition.reward,
            next_obs = transition.next_obs,
            next_action = self.act(transition.next_obs),  # on-policy
            done     = transition.done,
        )

    def learn_sarsa(self,
                    obs:         np.ndarray,
                    action:      int,
                    reward:      float,
                    next_obs:    np.ndarray,
                    next_action: int,
                    done:        bool) -> float:
        """
        Actualización SARSA on-policy correcta.

        Q(s,a) ← Q(s,a) + α [r + γ·Q(s',a') - Q(s,a)]

        Parámetros:
            next_action : acción REAL que tomará el agente en s'
                          (resultado de llamar act(next_obs))
        """
        s  = _discretize(obs,      self.n_bins)
        s_ = _discretize(next_obs, self.n_bins)

        if s not in self._Q or np.all(self._Q[s] == 0):
            self._states_seen += 1

        q_sa  = self._Q[s][action]
        q_s_a_ = 0.0 if done else self._Q[s_][next_action]
        target  = reward + self.gamma * q_s_a_
        td_err  = target - q_sa

        self._Q[s][action] += self.alpha * td_err
        self._last_loss     = float(td_err ** 2)
        self._updates      += 1
        self._episode_reward += reward

        return self._last_loss

    def reset_episode(self) -> None:
        """Resetea el estado de episodio y la memoria de paso anterior."""
        super().reset_episode()
        self._prev_obs    = None
        self._prev_action = None

    def save(self, path: str = "") -> None:
        if not path:
            path = self.checkpoint_path("qtable") + ".npz"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        states = list(self._Q.keys())
        if not states:
            print(f"[{self.name}] Q-table vacía, nada que guardar.")
            return

        keys   = np.array(states,                       dtype=np.int32)
        values = np.array([self._Q[s] for s in states], dtype=np.float32)
        np.savez_compressed(path, keys=keys, values=values,
                            epsilon=np.array([self.epsilon]))
        print(f"[{self.name}] Guardado: {path}  "
              f"({len(states)} estados, ε={self.epsilon:.3f})")

    def load(self, path: str) -> None:
        data = np.load(path, allow_pickle=False)
        self._Q = defaultdict(
            lambda: np.zeros(self.n_actions, dtype=np.float32)
        )
        for k, v in zip(data["keys"], data["values"]):
            self._Q[tuple(k.tolist())] = v.copy()
        if "epsilon" in data:
            self.epsilon = float(data["epsilon"][0])
        self._states_seen = len(data["keys"])
        print(f"[{self.name}] Cargado: {path}  "
              f"({self._states_seen} estados, ε={self.epsilon:.3f})")

    # ── Utilidades ─────────────────────────────────────────────────────────

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        return self._Q[_discretize(obs, self.n_bins)].copy()

    @property
    def table_size(self) -> int:
        return len(self._Q)

    @property
    def stats(self):
        base = super().stats
        base.update({
            "table_size":  self.table_size,
            "states_seen": self._states_seen,
            "updates":     self._updates,
            "last_td_err": round(self._last_loss ** 0.5, 4),
        })
        return base
