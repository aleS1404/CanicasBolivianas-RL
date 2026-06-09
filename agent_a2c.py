"""
agent_a2c.py  —  Canicas Bolivianas RL
Agente Advantage Actor-Critic (A2C) con GAE (Generalized Advantage Estimation).

Arquitectura (red compartida):
  Input(obs_size) → Dense(128, ReLU) → [actor_head | critic_head]
  Actor  head: Dense(128 → n_actions, Softmax)  → distribución de acciones
  Crítico head: Dense(128 → 1)                  → valor escalar V(s)

Algoritmo:
  Ventaja: A(s,a) = r + γV(s') - V(s)   (o GAE con λ para n_steps)
  Loss actor  = -log π(a|s) · A(s,a) - β·H(π)   (con entropía para explorar)
  Loss crítico = 0.5 · (V(s) - target)²
  Loss total  = loss_actor + c_v · loss_crítico

Ideal para nivel 3 (viento + rocas móviles) donde la tabla es inviable.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from typing import Optional, List, Tuple

from base_agent import BaseAgent, Transition
from config import CFG


# ─────────────────────────────────────────────
#  Red Actor-Crítico compartida
# ─────────────────────────────────────────────

class ActorCriticNet(nn.Module):
    """
    Red con cuerpo compartido y dos cabezas:
      - Actor:  distribución de probabilidad sobre acciones (softmax)
      - Crítico: valor escalar V(s)
    """

    def __init__(self, obs_size: int, n_actions: int, hidden: int):
        super().__init__()

        # Cuerpo compartido
        self.shared = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # Cabeza actor
        self.actor_head  = nn.Linear(hidden, n_actions)

        # Cabeza crítico
        self.critic_head = nn.Linear(hidden, 1)

        # Inicialización ortogonal (más estable para A2C)
        for layer in self.shared:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.constant_(layer.bias, 0)
        nn.init.orthogonal_(self.actor_head.weight,  gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.constant_(self.actor_head.bias,  0)
        nn.init.constant_(self.critic_head.bias, 0)

    def forward(self, x: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retorna:
            probs  : distribución de probabilidad sobre acciones [B, n_actions]
            values : valor V(s) escalar [B, 1]
        """
        features = self.shared(x)
        logits   = self.actor_head(features)
        probs    = F.softmax(logits, dim=-1)
        values   = self.critic_head(features)
        return probs, values

    def act(self, x: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Muestrea una acción y retorna (acción, log_prob, valor).
        Para uso en inferencia paso a paso.
        """
        probs, values = self.forward(x)
        dist   = torch.distributions.Categorical(probs)
        action = dist.sample()
        return action, dist.log_prob(action), values.squeeze(-1)


# ─────────────────────────────────────────────
#  Buffer de trayectoria (n_steps)
# ─────────────────────────────────────────────

class RolloutBuffer:
    """
    Almacena n_steps de experiencia para actualizar A2C.
    A diferencia del replay buffer de DQN, se vacía tras cada actualización.
    """

    def __init__(self, n_steps: int, obs_size: int):
        self.n_steps  = n_steps
        self.obs_size = obs_size
        self.reset()

    def reset(self):
        self.obs:      List[np.ndarray] = []
        self.actions:  List[int]        = []
        self.rewards:  List[float]      = []
        self.dones:    List[bool]       = []
        self.log_probs: List[float]     = []
        self.values:   List[float]      = []

    def push(self, obs, action, reward, done, log_prob, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    @property
    def ready(self) -> bool:
        return len(self.obs) >= self.n_steps

    def compute_returns_gae(self,
                             next_value: float,
                             gamma:      float,
                             gae_lambda: float
                             ) -> Tuple[List[float], List[float]]:
        """
        Calcula retornos y ventajas usando GAE(λ).

        GAE(λ) suaviza la estimación de la ventaja entre:
          - TD(0): A = r + γV(s') - V(s)        [λ=0, bajo sesgo, alta varianza]
          - MC:    A = G_t - V(s)                [λ=1, alto sesgo, baja varianza]
          - GAE:   ponderación exponencial        [λ∈(0,1), balance]
        """
        advantages = []
        returns    = []
        gae        = 0.0

        vals_ext = self.values + [next_value]

        for t in reversed(range(len(self.rewards))):
            delta = (self.rewards[t]
                     + gamma * vals_ext[t + 1] * (1 - float(self.dones[t]))
                     - vals_ext[t])
            gae   = delta + gamma * gae_lambda * (1 - float(self.dones[t])) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + vals_ext[t])

        return returns, advantages


# ─────────────────────────────────────────────
#  Agente A2C
# ─────────────────────────────────────────────

class A2CAgent(BaseAgent):
    """
    Agente A2C para Canicas Bolivianas — especialmente nivel 3.

    Acumula n_steps de experiencia en un rollout buffer y actualiza
    la red cada n_steps pasos (sin replay buffer ni target network).

    Parámetros:
        obs_size      : dimensión del vector de observación
        n_actions     : 24
        lr            : learning rate Adam
        gamma         : factor de descuento
        gae_lambda    : λ para GAE (0.95 recomendado)
        entropy_coef  : coeficiente de entropía (exploración)
        value_coef    : coeficiente de la pérdida del crítico
        n_steps       : pasos de rollout antes de actualizar
        hidden        : tamaño de las capas ocultas
        max_grad_norm : clip de gradiente
    """

    def __init__(self,
                 obs_size:      int,
                 n_actions:     int   = 24,
                 lr:            float = None,
                 gamma:         float = None,
                 gae_lambda:    float = None,
                 entropy_coef:  float = None,
                 value_coef:    float = None,
                 n_steps:       int   = None,
                 hidden:        int   = None,
                 max_grad_norm: float = None):
        super().__init__(obs_size, n_actions, name="A2C")

        self.lr            = lr            or CFG["a2c_lr"]
        self.gamma         = gamma         or CFG["a2c_gamma"]
        self.gae_lambda    = gae_lambda    or CFG["a2c_gae_lambda"]
        self.entropy_coef  = entropy_coef  or CFG["a2c_entropy_coef"]
        self.value_coef    = value_coef    or CFG["a2c_value_coef"]
        self.n_steps       = n_steps       or CFG["a2c_n_steps"]
        self.hidden        = hidden        or CFG["a2c_hidden"]
        self.max_grad_norm = max_grad_norm or CFG["a2c_max_grad_norm"]

        # A2C no usa ε-greedy: la exploración viene de la entropía del actor
        self.epsilon       = 0.0   # sin exploración aleatoria
        self.epsilon_min   = 0.0
        self.epsilon_decay = 1.0

        self.device = torch.device("cuda" if torch.cuda.is_available()
                                   else "cpu")

        # Red Actor-Crítico
        self.net = ActorCriticNet(obs_size, n_actions, self.hidden).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(),
                                    lr=self.lr, eps=1e-5)

        # Rollout buffer
        self.rollout = RolloutBuffer(self.n_steps, obs_size)

        # Métricas
        self._last_loss:       float = 0.0
        self._last_actor_loss: float = 0.0
        self._last_critic_loss: float = 0.0
        self._last_entropy:    float = 0.0
        self._update_count:    int   = 0
        self._losses: List[float]    = []

    # ── Interfaz BaseAgent ─────────────────────────────────────────────────

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        """
        Muestrea una acción de la distribución del actor.
        Si greedy=True, elige el argmax (evaluación).
        """
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            probs, value = self.net(t)
            probs  = probs.squeeze(0).cpu().numpy()
            value  = value.squeeze().item()

        if greedy:
            action = int(np.argmax(probs))
        else:
            # Muestreo de la distribución (exploración estocástica)
            action = int(np.random.choice(self.n_actions, p=probs))

        # Guardar log_prob y value para el rollout buffer
        log_prob = float(np.log(probs[action] + 1e-8))
        self._last_log_prob = log_prob
        self._last_value    = value
        self._total_steps  += 1
        return action

    def learn(self, transition: Transition) -> Optional[float]:
        """
        Almacena la transición en el rollout buffer.
        Cuando el buffer está lleno (n_steps), actualiza la red.
        """
        self.rollout.push(
            obs      = transition.obs,
            action   = transition.action,
            reward   = transition.reward,
            done     = transition.done,
            log_prob = self._last_log_prob,
            value    = self._last_value,
        )
        self._episode_reward += transition.reward

        if not self.rollout.ready:
            return None

        return self._update(next_obs=transition.next_obs,
                            next_done=transition.done)

    def _update(self, next_obs: np.ndarray, next_done: bool) -> float:
        """
        Actualización A2C con GAE:
          1. Estima V(s_{t+n}) con la red crítica
          2. Calcula retornos y ventajas con GAE(λ)
          3. Calcula pérdidas de actor y crítico
          4. Backprop + clip de gradiente
        """
        # Valor del estado siguiente
        with torch.no_grad():
            t_next = torch.FloatTensor(next_obs).unsqueeze(0).to(self.device)
            _, next_val = self.net(t_next)
            next_value  = 0.0 if next_done else next_val.item()

        # GAE: retornos y ventajas
        returns, advantages = self.rollout.compute_returns_gae(
            next_value, self.gamma, self.gae_lambda
        )

        # Convertir a tensores
        obs_t   = torch.FloatTensor(
                      np.array(self.rollout.obs)
                  ).to(self.device)
        acts_t  = torch.LongTensor(self.rollout.actions).to(self.device)
        rets_t  = torch.FloatTensor(returns).to(self.device)
        adv_t   = torch.FloatTensor(advantages).to(self.device)

        # Normalizar ventajas (estabilidad numérica)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        # Forward pass
        probs, values = self.net(obs_t)
        dist          = torch.distributions.Categorical(probs)
        log_probs     = dist.log_prob(acts_t)
        entropy       = dist.entropy().mean()
        values        = values.squeeze(-1)

        # Pérdida del actor: -E[log π(a|s) · A(s,a)]
        actor_loss  = -(log_probs * adv_t.detach()).mean()

        # Pérdida del crítico: 0.5 * MSE(V(s), retorno)
        critic_loss = 0.5 * F.mse_loss(values, rets_t)

        # Pérdida total
        loss = (actor_loss
                + self.value_coef  * critic_loss
                - self.entropy_coef * entropy)

        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        # Guardar métricas
        self._last_loss        = float(loss.item())
        self._last_actor_loss  = float(actor_loss.item())
        self._last_critic_loss = float(critic_loss.item())
        self._last_entropy     = float(entropy.item())
        self._update_count    += 1
        self._losses.append(self._last_loss)

        # Limpiar rollout
        self.rollout.reset()

        return self._last_loss

    def decay_epsilon(self) -> float:
        """A2C no usa ε-greedy. Retorna 0.0."""
        return 0.0

    # ── Guardar / Cargar ───────────────────────────────────────────────────

    def save(self, path: str = "") -> None:
        if not path:
            path = self.checkpoint_path("weights") + ".pt"
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "net":       self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps":     self._total_steps,
            "episodes":  self._total_episodes,
            "obs_size":  self.obs_size,
            "n_actions": self.n_actions,
            "hidden":    self.hidden,
        }, path)
        print(f"[{self.name}] Guardado: {path}  "
              f"(pasos={self._total_steps})")

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self._total_steps    = ckpt.get("steps",    0)
        self._total_episodes = ckpt.get("episodes", 0)
        print(f"[{self.name}] Cargado: {path}  "
              f"(pasos={self._total_steps})")

    # ── Utilidades ─────────────────────────────────────────────────────────

    def action_probs(self, obs: np.ndarray) -> np.ndarray:
        """Distribución de probabilidad sobre las 24 acciones (para heatmap)."""
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            probs, _ = self.net(t)
            return probs.squeeze(0).cpu().numpy()

    def value_estimate(self, obs: np.ndarray) -> float:
        """Estimación del crítico V(s) para el estado actual."""
        with torch.no_grad():
            t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            _, v = self.net(t)
            return float(v.item())

    @property
    def avg_loss(self) -> float:
        if not self._losses:
            return 0.0
        return float(np.mean(self._losses[-100:]))

    @property
    def stats(self):
        base = super().stats
        base.update({
            "update_count":   self._update_count,
            "avg_loss":       round(self.avg_loss,             5),
            "actor_loss":     round(self._last_actor_loss,     5),
            "critic_loss":    round(self._last_critic_loss,    5),
            "entropy":        round(self._last_entropy,        5),
            "device":         str(self.device),
        })
        return base
