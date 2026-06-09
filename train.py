"""
train.py  —  Canicas Bolivianas RL
Loop de entrenamiento unificado con self-play para todos los agentes.

Uso:
    python train.py --agent dqn    --level 1 --episodes 3000 --seed 42
    python train.py --agent qlearn --level 1 --episodes 3000 --seed 42
    python train.py --agent sarsa  --level 2 --episodes 3000 --seed 42
    python train.py --agent a2c    --level 3 --episodes 3000 --seed 42

Flags opcionales:
    --render          muestra pygame durante el entrenamiento (lento)
    --eval-only       solo evalúa un checkpoint existente (requiere --load)
    --load PATH       carga checkpoint antes de entrenar
    --save-interval N guarda checkpoint cada N episodios (default: config)
    --no-plots        no genera gráficas al final

Esquema de self-play:
    A1 = agente en entrenamiento (aprende)
    A2 = copia frozen del agente A1 que se actualiza cada N episodios
    En SARSA/Q-Learning el rival usa act() greedy desde la misma tabla.

Salidas:
    checkpoints/{agent}_{label}.{ext}   checkpoint periódico
    plots/training_{agent}_lvl{N}.png   curvas de aprendizaje
    logs/training_{agent}_lvl{N}.csv    log completo por episodio
"""

import argparse
import os
import sys
import time
import csv
import numpy as np

from marble_env import MarbleEnv
from base_agent import Transition
from agent_qlearning import QLearningAgent
from agent_sarsa     import SARSAAgent
from dqn_agent       import DQNAgent
from agent_a2c       import A2CAgent
from config import CFG


# ─────────────────────────────────────────────
#  Fábrica de agentes
# ─────────────────────────────────────────────

def make_agent(agent_name: str, obs_size: int):
    """Crea el agente correcto según el nombre."""
    name = agent_name.lower()
    if name in ("qlearn", "q", "qlearning"):
        return QLearningAgent(obs_size)
    elif name == "sarsa":
        return SARSAAgent(obs_size)
    elif name == "dqn":
        return DQNAgent(obs_size)
    elif name in ("a2c", "actor"):
        return A2CAgent(obs_size)
    else:
        raise ValueError(f"Agente desconocido: '{agent_name}'. "
                         f"Opciones: qlearn, sarsa, dqn, a2c")


# ─────────────────────────────────────────────
#  Rival para self-play
# ─────────────────────────────────────────────

class SelfPlayRival:
    """
    Envuelve cualquier agente como rival frozen para self-play.
    Dependiendo del tipo de agente, usa métodos distintos:
      - DQN:  act_as_rival() (red congelada)
      - Tabular: act() greedy (misma tabla, sin exploración)
      - A2C:  act() greedy (misma red, sin muestreo)
    """

    def __init__(self, agent):
        self._agent = agent

    def act(self, obs: np.ndarray) -> int:
        if isinstance(self._agent, DQNAgent):
            return self._agent.act_as_rival(obs)
        else:
            return self._agent.act(obs, greedy=True)

    def update(self):
        """Sincroniza el rival con el estado actual del agente."""
        if isinstance(self._agent, DQNAgent):
            self._agent.update_rival()
        # Tabular y A2C: comparten la misma estructura, ya están sincronizados


# ─────────────────────────────────────────────
#  Logger CSV
# ─────────────────────────────────────────────

class TrainingLogger:
    """
    Guarda el historial de entrenamiento en CSV y en memoria.
    El CSV permite reproducir gráficas sin re-entrenar.
    """

    COLUMNS = [
        "episode", "steps", "reward_a1", "reward_a2",
        "captured_a1", "captured_a2", "winner",
        "epsilon", "loss", "duration_s",
    ]

    def __init__(self, path: str):
        self.path    = path
        self.records = []
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._file   = open(path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.COLUMNS)
        self._writer.writeheader()

    def log(self, **kwargs):
        row = {col: kwargs.get(col, "") for col in self.COLUMNS}
        self._writer.writerow(row)
        self._file.flush()
        self.records.append(row)

    def close(self):
        self._file.close()

    def rewards_a1(self) -> list:
        return [float(r["reward_a1"]) for r in self.records]

    def rewards_a2(self) -> list:
        return [float(r["reward_a2"]) for r in self.records]

    def win_rate(self, window: int = 100) -> list:
        """Tasa de victorias de A1 en ventanas de `window` episodios."""
        winners = [1 if r["winner"] == "A1" else 0 for r in self.records]
        rates   = []
        for i in range(len(winners)):
            start = max(0, i - window + 1)
            rates.append(np.mean(winners[start:i + 1]))
        return rates

    def epsilons(self) -> list:
        return [float(r["epsilon"]) for r in self.records]

    def losses(self) -> list:
        vals = []
        for r in self.records:
            try:
                vals.append(float(r["loss"]))
            except (ValueError, TypeError):
                vals.append(0.0)
        return vals


# ─────────────────────────────────────────────
#  Loop de un episodio
# ─────────────────────────────────────────────

def run_episode(env:      MarbleEnv,
                agent:    object,
                rival:    SelfPlayRival,
                renderer: object = None,
                training: bool   = True) -> dict:
    """
    Ejecuta un episodio completo.

    Retorna dict con métricas del episodio:
        reward_a1, reward_a2, steps, captured_a1, captured_a2,
        winner, total_loss, n_updates
    """
    obs, _         = env.reset()
    agent.reset_episode()

    ep_reward    = {0: 0.0, 1: 0.0}
    total_loss   = 0.0
    n_updates    = 0
    done         = False

    # Para SARSA: necesitamos la acción del próximo paso
    prev_obs    = None
    prev_action = None

    while not done:
        cur = env.current_agent   # 0 = agente en entrenamiento, 1 = rival

        if cur == 0:
            # Agente en entrenamiento
            action = agent.act(obs, greedy=not training)
        else:
            # Rival frozen
            action = rival.act(obs)

        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Actualizar agente solo en su turno
        if cur == 0 and training:
            t = Transition(obs, action, reward, next_obs, done, agent_id=0)

            if isinstance(agent, SARSAAgent):
                # SARSA on-policy: necesita la acción real del siguiente estado
                if prev_obs is not None:
                    next_action = agent.act(next_obs)
                    loss = agent.learn_sarsa(
                        obs      = prev_obs,
                        action   = prev_action,
                        reward   = reward,
                        next_obs = next_obs,
                        next_action = next_action,
                        done     = done,
                    )
                    if loss is not None:
                        total_loss += loss
                        n_updates  += 1
                prev_obs    = obs
                prev_action = action
            else:
                loss = agent.learn(t)
                if loss is not None:
                    total_loss += loss
                    n_updates  += 1

        ep_reward[cur] += reward
        obs = next_obs

        # Render opcional
        if renderer is not None:
            renderer.push_reward(reward, cur)
            ok = renderer.draw(info["last_event"])
            if not ok:
                return None   # ventana cerrada

    # Determinar ganador
    cap = info["captured"]
    if cap[0] > cap[1]:
        winner = "A1"
    elif cap[1] > cap[0]:
        winner = "A2"
    else:
        winner = "draw"

    return {
        "reward_a1":   ep_reward[0],
        "reward_a2":   ep_reward[1],
        "steps":       info["step"],
        "captured_a1": cap[0],
        "captured_a2": cap[1],
        "winner":      winner,
        "total_loss":  total_loss,
        "n_updates":   n_updates,
    }


# ─────────────────────────────────────────────
#  Evaluación periódica
# ─────────────────────────────────────────────

def evaluate(env:    MarbleEnv,
             agent:  object,
             rival:  SelfPlayRival,
             n_eps:  int = 20) -> dict:
    """
    Evalúa el agente en modo greedy (sin exploración).
    Retorna métricas promedio sobre n_eps episodios.
    """
    rewards, wins, caps = [], [], []
    for _ in range(n_eps):
        result = run_episode(env, agent, rival, training=False)
        if result is None:
            break
        rewards.append(result["reward_a1"])
        wins.append(1 if result["winner"] == "A1" else 0)
        caps.append(result["captured_a1"])

    return {
        "avg_reward":  float(np.mean(rewards)) if rewards else 0.0,
        "win_rate":    float(np.mean(wins))    if wins    else 0.0,
        "avg_captures": float(np.mean(caps))   if caps    else 0.0,
    }


# ─────────────────────────────────────────────
#  Loop principal de entrenamiento
# ─────────────────────────────────────────────

def train(args):
    """Loop principal. Llamado desde __main__ o importado."""

    print("=" * 60)
    print(f"  Canicas Bolivianas RL — Entrenamiento")
    print(f"  Agente : {args.agent.upper()}")
    print(f"  Nivel  : {args.level}")
    print(f"  Episodios: {args.episodes}")
    print(f"  Semilla: {args.seed}")
    print("=" * 60)

    # ── Entorno
    render_mode = "human" if args.render else None
    env = MarbleEnv(level=args.level,
                    render_mode=render_mode,
                    seed=args.seed)
    obs, _ = env.reset(seed=args.seed)
    obs_size = obs.shape[0]

    # ── Agente y rival
    agent = make_agent(args.agent, obs_size)
    rival = SelfPlayRival(agent)

    # ── Cargar checkpoint si se especificó
    if args.load:
        agent.load(args.load)
        print(f"  Checkpoint cargado: {args.load}")

    # ── Renderer
    renderer = None
    if args.render:
        from renderer import MarbleRenderer
        renderer = MarbleRenderer(env)

    # ── Logger CSV
    os.makedirs("logs", exist_ok=True)
    log_path = os.path.join(
        "logs",
        f"training_{agent.name.lower().replace(' ', '_')}_lvl{args.level}.csv"
    )
    logger = TrainingLogger(log_path)

    # ── Variables de seguimiento
    best_win_rate  = 0.0
    save_interval  = args.save_interval or CFG["save_interval"]
    eval_interval  = CFG["eval_interval"]
    eval_episodes  = CFG["eval_episodes"]
    total_episodes = args.episodes

    print(f"\n  obs_size={obs_size}  |  acciones=24  |  "
          f"render={'sí' if args.render else 'no (headless)'}")
    print(f"  Log CSV: {log_path}")
    print(f"  Checkpoints: {CFG['checkpoint_dir']}/")
    print()

    # ── Bucle de episodios
    for ep in range(1, total_episodes + 1):
        t0     = time.time()
        result = run_episode(env, agent, rival, renderer, training=True)

        if result is None:
            print("\nVentana cerrada por el usuario.")
            break

        # Decaimiento de epsilon
        agent.decay_epsilon()

        # Actualizar rival periódicamente
        if ep % CFG["dqn_selfplay_swap"] == 0:
            rival.update()

        duration = time.time() - t0
        avg_loss = (result["total_loss"] / result["n_updates"]
                    if result["n_updates"] > 0 else 0.0)

        # Registrar en CSV
        logger.log(
            episode    = ep,
            steps      = result["steps"],
            reward_a1  = round(result["reward_a1"],  3),
            reward_a2  = round(result["reward_a2"],  3),
            captured_a1 = result["captured_a1"],
            captured_a2 = result["captured_a2"],
            winner     = result["winner"],
            epsilon    = round(agent.epsilon, 4),
            loss       = round(avg_loss, 6),
            duration_s = round(duration, 3),
        )

        # Actualizar HUD
        if renderer is not None:
            renderer.set_training_state(
                episode     = ep,
                epsilon     = agent.epsilon,
                method_name = agent.name,
                reward_a1   = result["reward_a1"],
                reward_a2   = result["reward_a2"],
            )

        # ── Evaluación periódica
        if ep % eval_interval == 0:
            eval_result = evaluate(env, agent, rival, eval_episodes)
            wr  = eval_result["win_rate"]
            tag = " ★ MEJOR" if wr > best_win_rate else ""
            if wr > best_win_rate:
                best_win_rate = wr
                agent.save(
                    agent.checkpoint_path(f"best_lvl{args.level}")
                    + (".npz" if isinstance(agent, (QLearningAgent, SARSAAgent))
                       else ".pt")
                )

            # Imprimir resumen en consola
            recent_rewards = logger.rewards_a1()[-eval_interval:]
            avg_r = np.mean(recent_rewards) if recent_rewards else 0.0
            print(
                f"  Ep {ep:5d}/{total_episodes}"
                f"  ε={agent.epsilon:.3f}"
                f"  r̄={avg_r:+6.2f}"
                f"  win={wr*100:5.1f}%"
                f"  cap={eval_result['avg_captures']:.1f}"
                f"  loss={avg_loss:.4f}"
                f"{tag}"
            )

        # ── Checkpoint periódico
        if ep % save_interval == 0:
            label = f"ep{ep}_lvl{args.level}"
            ext   = (".npz" if isinstance(agent, (QLearningAgent, SARSAAgent))
                     else ".pt")
            agent.save(agent.checkpoint_path(label) + ext)

    # ── Checkpoint final
    label_final = f"final_lvl{args.level}"
    ext_final   = (".npz" if isinstance(agent, (QLearningAgent, SARSAAgent))
                   else ".pt")
    agent.save(agent.checkpoint_path(label_final) + ext_final)
    logger.close()

    print()
    print(f"  Entrenamiento completado.")
    print(f"  Mejor win rate: {best_win_rate * 100:.1f}%")
    print(f"  Log guardado: {log_path}")

    # ── Gráficas automáticas al finalizar
    if not args.no_plots:
        print(f"  Generando gráficas...")
        from evaluate import plot_training_curves
        plot_path = plot_training_curves(
            logger    = logger,
            agent_name = agent.name,
            level     = args.level,
            save_dir  = CFG["plots_dir"],
        )
        print(f"  Gráficas: {plot_path}")

    env.close()
    if renderer is not None:
        renderer.close()

    return logger


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Entrenamiento RL para Canicas Bolivianas"
    )
    p.add_argument("--agent",
                   default="dqn",
                   choices=["qlearn", "sarsa", "dqn", "a2c"],
                   help="Agente a entrenar")
    p.add_argument("--level",
                   type=int, default=1, choices=[1, 2, 3],
                   help="Nivel de dificultad (1-3)")
    p.add_argument("--episodes",
                   type=int, default=CFG["train_episodes"],
                   help="Número de episodios")
    p.add_argument("--seed",
                   type=int, default=CFG["seed"],
                   help="Semilla aleatoria")
    p.add_argument("--render",
                   action="store_true",
                   help="Mostrar pygame durante entrenamiento")
    p.add_argument("--load",
                   type=str, default="",
                   help="Ruta al checkpoint a cargar")
    p.add_argument("--save-interval",
                   type=int, default=0,
                   help="Guardar checkpoint cada N episodios")
    p.add_argument("--no-plots",
                   action="store_true",
                   help="No generar gráficas al finalizar")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
