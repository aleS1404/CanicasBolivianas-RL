"""
dqn_agent.py  —  Canicas Bolivianas RL
Agente Deep Q-Network (DQN) con:
  - Replay buffer (experience replay)
  - Target network (estabilidad)
  - Self-play: rival frozen que se actualiza cada N episodios
  - ε-greedy con decaimiento exponencial

Arquitectura de la red Q:
  Input (obs_size) → Dense(128, ReLU) → Dense(64, ReLU) → Output(24)

Algoritmo (off-policy):
  Q(s,a) ← r + γ · max_a' Q_target(s', a')   (si no terminal)
  Loss = MSE(Q(s,a), target)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from typing import Optional, List, Tuple

from base_agent import BaseAgent, Transition
from config import CFG


# ─────────────────────────────────────────────
#  Red neuronal Q
# ─────────────────────────────────────────────

class QNetwork(nn.Module):
    """
    Red neuronal que aproxima Q(s, a) para todas las acciones a la vez.
    Salida: vector de tamaño n_actions con el valor Q de cada acción.
    """

    def __init__(self, obs_size: int, n_actions: int, hidden: List[int]):
        super().__init__()
        layers = []
        in_size = obs_size
        for h in hidden:
            layers += [nn.Linear(in_size, h), nn.ReLU()]
            in_size  = h
        layers.append(nn.Linear(in_size, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────
#  Replay Buffer
# ─────────────────────────────────────────────

class ReplayBuffer:
    """
    Buffer circular de experiencias (s, a, r, s', done).
    Permite muestreo aleatorio de mini-batches para romper
    correlaciones temporales en el entrenamiento.
    """

    def __init__(self, capacity: int):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, transition: Transition) -> None:
        self.buffer.append(transition)

    def sample(self, batch_size: int) -> List[Transition]:
        indices = np.random.choice(len(self.buffer),
                                   size=batch_size,
                                   replace=False)
        return [self.buffer[i] for i in indices]

    def __len__(self) -> int:
        return len(self.buffer)

    @property
    def ready(self) -> bool:
        """True cuando hay suficientes experiencias para un batch."""
        return len(self) >= CFG["dqn_batch_size"]


# ─────────────────────────────────────────────
#  Agente DQN
# ─────────────────────────────────────────────

class DQNAgent(BaseAgent):
    """
    Agente DQN para Canicas Bolivianas.

    Self-play: mantiene una copia congelada de sí mismo como rival.
    Cada `selfplay_swap` episodios se actualiza el rival con los pesos actuales.

    Parámetros:
        obs_size       : dimensión del vector de observación
        n_actions      : 24
        lr             : learning rate Adam
        gamma          : factor de descuento
        hidden         : lista de tamaños de capas ocultas
        buffer_size    : capacidad del replay buffer
        batch_size     : tamaño del mini-batch
        target_update  : pasos entre actualizaciones de la target network
        selfplay_swap  : episodios entre actualizaciones del rival frozen
    """

    def __init__(self,
                 obs_size:      int,
                 n_actions:     int   = 24,
                 lr:            float = None,
                 gamma:         float = None,
                 hidden:        List[int] = None,
                 buffer_size:   int   = None,
                 batch_size:    int   = None,
                 target_update: int   = None,
                 selfplay_swap: int   = None):
        super().__init__(obs_size, n_actions, name="DQN")

        self.lr            = lr            or CFG["dqn_lr"]
        self.gamma         = gamma         or CFG["dqn_gamma"]
        self.hidden        = hidden        or CFG["dqn_hidden"]
        self.batch_size    = batch_size    or CFG["dqn_batch_size"]
        self.target_update = target_update or CFG["dqn_target_update"]
        self.selfplay_swap = selfplay_swap or CFG["dqn_selfplay_swap"]

        self.epsilon       = CFG["dqn_epsilon_start"]
        self.epsilon_min   = CFG["dqn_epsilon_min"]
        self.epsilon_decay = CFG["dqn_epsilon_decay"]

        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")

        # Red Q principal y target network
        self.q_net      = QNetwork(obs_size, n_actions, self.hidden).to(self.device)
        self.target_net = QNetwork(obs_size, n_actions, self.hidden).to(self.device)
        self._sync_target()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.lr)
        self.loss_fn   = nn.MSELoss()

        # Replay buffer
        self.buffer = ReplayBuffer(buffer_size or CFG["dqn_buffer_size"])

        # Red rival frozen para self-play
        self.rival_net: Optional[QNetwork] = None
        self._init_rival()

        # Contadores
        self._update_steps  = 0
        self._last_loss     = 0.0
        self._losses: List[float] = []

    # ── Self-play ──────────────────────────────────────────────────────────

    def _init_rival(self):
        """Inicializa la red rival como copia del estado actual."""
        self.rival_net = QNetwork(self.obs_size,
                                  self.n_actions,
                                  self.hidden).to(self.device)
        self.rival_net.load_state_dict(self.q_net.state_dict())
        self.rival_net.eval()

    def update_rival(self):
        """
        Actualiza la red rival con los pesos actuales del agente.
        Llamar desde train.py cada `selfplay_swap` episodios.
        """
        self.rival_net.load_state_dict(self.q_net.state_dict())
        self.rival_net.eval()

    def act_as_rival(self, obs: np.ndarray) -> int:
        """
        Acción greedy del rival frozen (para self-play).
        Siempre greedy: el rival no explora.
        """
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            q = self.rival_net(t).squeeze(0).cpu().numpy()
        return int(np.argmax(q))

    # ── Interfaz BaseAgent ─────────────────────────────────────────────────

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """ε-greedy con la red Q principal."""
        if not greedy and np.random.random() < self.epsilon:
            action = int(np.random.randint(self.n_actions))
        else:
            with torch.no_grad():
                t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
                q = self.q_net(t).squeeze(0).cpu().numpy()
            action = int(np.argmax(q))

        self._total_steps += 1
        return action

    def learn(self, transition: Transition) -> Optional[float]:
        """
        Guarda la transición en el buffer y, si hay suficientes
        experiencias, entrena con un mini-batch.
        """
        self.buffer.push(transition)
        self._episode_reward += transition.reward

        if not self.buffer.ready:
            return None

        return self._train_step()

    def _train_step(self) -> float:
        """Actualización DQN con un mini-batch del replay buffer."""
        batch = self.buffer.sample(self.batch_size)

        obs_b      = torch.FloatTensor(
                         np.array([t.obs      for t in batch])
                     ).to(self.device)
        next_obs_b = torch.FloatTensor(
                         np.array([t.next_obs for t in batch])
                     ).to(self.device)
        actions_b  = torch.LongTensor(
                         [t.action  for t in batch]
                     ).to(self.device)
        rewards_b  = torch.FloatTensor(
                         [t.reward  for t in batch]
                     ).to(self.device)
        dones_b    = torch.FloatTensor(
                         [float(t.done) for t in batch]
                     ).to(self.device)

        # Q(s, a) — valores actuales
        q_values = self.q_net(obs_b)
        q_sa     = q_values.gather(1, actions_b.unsqueeze(1)).squeeze(1)

        # Target: r + γ · max_a' Q_target(s', a')
        with torch.no_grad():
            max_q_next = self.target_net(next_obs_b).max(dim=1)[0]
            target     = rewards_b + self.gamma * max_q_next * (1 - dones_b)

        loss = self.loss_fn(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping para estabilidad
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._update_steps += 1
        self._last_loss     = float(loss.item())
        self._losses.append(self._last_loss)

        # Sincronizar target network cada N pasos
        if self._update_steps % self.target_update == 0:
            self._sync_target()

        return self._last_loss

    def _sync_target(self):
        """Copia los pesos de q_net a target_net."""
        self.target_net.load_state_dict(self.q_net.state_dict())

    def reset_episode(self) -> None:
        super().reset_episode()
        # Actualizar rival cada selfplay_swap episodios
        if self._total_episodes % self.selfplay_swap == 0:
            self.update_rival()

    # ── Guardar / Cargar ───────────────────────────────────────────────────

    def save(self, path: str = "") -> None:
        if not path:
            path = self.checkpoint_path("weights") + ".pt"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "q_net":      self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "epsilon":    self.epsilon,
            "steps":      self._total_steps,
            "episodes":   self._total_episodes,
            "obs_size":   self.obs_size,
            "n_actions":  self.n_actions,
            "hidden":     self.hidden,
        }, path)
        print(f"[{self.name}] Guardado: {path}  "
              f"(pasos={self._total_steps}, ε={self.epsilon:.3f})")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon        = ckpt.get("epsilon", self.epsilon_min)
        self._total_steps   = ckpt.get("steps",   0)
        self._total_episodes = ckpt.get("episodes", 0)
        self._sync_target()
        self._init_rival()
        print(f"[{self.name}] Cargado: {path}  "
              f"(pasos={self._total_steps}, ε={self.epsilon:.3f})")

    # ── Utilidades ─────────────────────────────────────────────────────────

    def q_values(self, obs: np.ndarray) -> np.ndarray:
        """Retorna los valores Q para visualización/heatmap."""
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            return self.q_net(t).squeeze(0).cpu().numpy()

    @property
    def avg_loss(self) -> float:
        if not self._losses:
            return 0.0
        recent = self._losses[-100:]
        return float(np.mean(recent))

    @property
    def stats(self):
        base = super().stats
        base.update({
            "buffer_size":   len(self.buffer),
            "update_steps":  self._update_steps,
            "avg_loss":      round(self.avg_loss, 5),
            "device":        str(self.device),
        })
        return base
