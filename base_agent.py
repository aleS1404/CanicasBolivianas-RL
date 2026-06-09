"""
base_agent.py  —  Canicas Bolivianas RL
Clase base abstracta que todos los agentes RL deben implementar.

Interfaz común:
  act(obs)            →  int           acción elegida (0-23)
  learn(transition)   →  float | None  pérdida (si aplica)
  decay_epsilon()     →  None          reduce ε tras cada episodio
  save(path)          →  None          guarda pesos/tabla en disco
  load(path)          →  None          carga pesos/tabla desde disco
  reset_episode()     →  None          reinicia estado interno por episodio

Atributos públicos que train.py espera en todos los agentes:
  .epsilon            float   valor actual de ε
  .name               str     nombre del agente ("Q-Learning", "DQN", etc.)
  .n_actions          int     24
  .obs_size           int     dimensión del vector de observación
"""

import os
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any

from config import CFG


class Transition:
    """
    Contenedor de una transición (s, a, r, s', done).
    Todos los agentes reciben Transition en learn().
    """
    __slots__ = ("obs", "action", "reward", "next_obs", "done", "agent_id")

    def __init__(self,
                 obs:      np.ndarray,
                 action:   int,
                 reward:   float,
                 next_obs: np.ndarray,
                 done:     bool,
                 agent_id: int = 0):
        self.obs      = obs
        self.action   = action
        self.reward   = float(reward)
        self.next_obs = next_obs
        self.done     = bool(done)
        self.agent_id = agent_id

    def __repr__(self):
        return (f"Transition(a={self.action}, r={self.reward:.2f}, "
                f"done={self.done}, agent={self.agent_id})")


class BaseAgent(ABC):
    """
    Clase abstracta base para todos los agentes de Canicas RL.

    Subclases concretas: QLearningAgent, SARSAAgent, DQNAgent, A2CAgent.
    Todas deben implementar act(), learn(), save() y load().
    """

    def __init__(self,
                 obs_size:  int,
                 n_actions: int = 24,
                 name:      str = "BaseAgent"):
        self.obs_size  = obs_size
        self.n_actions = n_actions
        self.name      = name

        # ε-greedy (sobrescribir en subclase si se quiere otro esquema)
        self.epsilon     = CFG["ql_epsilon_start"]
        self.epsilon_min = CFG["ql_epsilon_min"]
        self.epsilon_decay = CFG["ql_epsilon_decay"]

        # Métricas internas (actualizadas por learn())
        self._total_steps   = 0
        self._total_episodes = 0
        self._episode_reward = 0.0

    # ── Métodos abstractos (obligatorios en subclases) ─────────────────────

    @abstractmethod
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """
        Elige una acción dado el estado actual.

        Parámetros:
            obs    : vector de observación float32 normalizado [0,1]
            greedy : si True, elige siempre la mejor acción (sin exploración)

        Retorna:
            int en [0, n_actions-1]
        """
        ...

    @abstractmethod
    def learn(self, transition: Transition) -> Optional[float]:
        """
        Actualiza los parámetros del agente con una transición.

        Retorna la pérdida (loss) como float si aplica, o None.
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Persiste el estado del agente (Q-table, pesos, etc.) en `path`."""
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Carga el estado del agente desde `path`."""
        ...

    # ── Métodos con implementación por defecto ─────────────────────────────

    def decay_epsilon(self) -> float:
        """
        Reduce ε multiplicativamente.
        Llamar UNA vez al final de cada episodio.
        Retorna el nuevo valor de ε.
        """
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay,
        )
        return self.epsilon

    def reset_episode(self) -> None:
        """
        Limpia el estado interno por episodio.
        Subclases con estado recurrente (RNN, etc.) deben sobreescribir.
        """
        self._episode_reward = 0.0
        self._total_episodes += 1

    def _greedy_action(self, q_values: np.ndarray) -> int:
        """Acción greedy: argmax con desempate aleatorio."""
        max_q = np.max(q_values)
        candidates = np.where(q_values == max_q)[0]
        return int(np.random.choice(candidates))

    def _epsilon_greedy(self, q_values: np.ndarray,
                        greedy: bool = False) -> int:
        """
        Política ε-greedy.
        Si greedy=True, ignora ε y elige siempre la mejor acción.
        """
        if greedy or np.random.random() > self.epsilon:
            return self._greedy_action(q_values)
        return int(np.random.randint(self.n_actions))

    def checkpoint_path(self, label: str = "") -> str:
        """Ruta estándar de checkpoint: checkpoints/{name}_{label}.ext"""
        os.makedirs(CFG["checkpoint_dir"], exist_ok=True)
        tag = f"_{label}" if label else ""
        return os.path.join(CFG["checkpoint_dir"],
                            f"{self.name.lower().replace(' ', '_')}{tag}")

    @property
    def stats(self) -> Dict[str, Any]:
        """Diccionario de estadísticas para train.py y evaluate.py."""
        return {
            "name":           self.name,
            "epsilon":        round(self.epsilon, 4),
            "total_steps":    self._total_steps,
            "total_episodes": self._total_episodes,
        }

    def __repr__(self) -> str:
        return (f"{self.name}(ε={self.epsilon:.3f}, "
                f"steps={self._total_steps}, "
                f"eps={self._total_episodes})")
