"""
demo.py  —  Canicas Bolivianas RL
Carga un agente entrenado y lo muestra jugando en tiempo real con pygame.

Uso:
    python demo.py --agent dqn   --level 1 --load checkpoints/dqn_best_lvl1.pt
    python demo.py --agent qlearn --level 1 --load checkpoints/q-learning_best_lvl1.npz
    python demo.py --agent a2c   --level 3 --load checkpoints/a2c_best_lvl3.pt
    python demo.py --agent dqn   --level 1   # sin --load: juega con agente sin entrenar

Flags:
    --slow          pausa 0.5s entre turnos (para observar decisiones)
    --show-qvals    dibuja los Q-values de cada acción en el tablero
    --episodes N    número de episodios a demostrar (default: infinito)
    --vs-human      modo interactivo: tú controlas A2 con el teclado (WASD)

Controles durante la demo:
    ESC / Q        salir
    SPACE          pausar / reanudar
    S              alternar modo lento
    R              reiniciar episodio
    → / ←          aumentar / reducir velocidad
"""

import argparse
import os
import sys
import time
import numpy as np
import pygame

from marble_env import MarbleEnv, ACTION_TABLE
from renderer   import MarbleRenderer
from config     import CFG


# ─────────────────────────────────────────────
#  Carga de agente
# ─────────────────────────────────────────────

def load_agent(agent_name: str, obs_size: int, checkpoint: str):
    """Crea e inicializa el agente, cargando checkpoint si existe."""
    from train import make_agent
    agent = make_agent(agent_name, obs_size)

    if checkpoint and os.path.exists(checkpoint):
        agent.load(checkpoint)
        print(f"  Checkpoint cargado: {checkpoint}")
    elif checkpoint:
        print(f"  Checkpoint no encontrado: {checkpoint}")
        print("  Continuando con agente sin entrenar (acciones aleatorias).")
    else:
        print("  Sin checkpoint — el agente jugará con pesos iniciales.")

    return agent


# ─────────────────────────────────────────────
#  Overlay de Q-values en el tablero
# ─────────────────────────────────────────────

def draw_qval_overlay(screen:   pygame.Surface,
                      agent,
                      obs:      np.ndarray,
                      env:      MarbleEnv,
                      cell:     int,
                      font:     pygame.font.Font):
    """
    Dibuja los Q-values de las 24 acciones como números pequeños
    alrededor de la posición de la canica activa.
    Solo se muestran las 8 mejores acciones para no saturar la pantalla.
    """
    if not hasattr(agent, "q_values"):
        return

    q_vals = agent.q_values(obs)
    agent_id = env.current_agent
    r, c = env.marble_positions[agent_id]
    cx = c * cell + cell // 2
    cy = r * cell + cell // 2

    # Las 8 mejores acciones
    top8 = np.argsort(q_vals)[-8:]
    q_min, q_max = q_vals[top8].min(), q_vals[top8].max()
    q_range = q_max - q_min or 1.0

    for action_idx in top8:
        direction, force = ACTION_TABLE[action_idx]
        dc, dr = direction
        # Posición del label: en la dirección de la acción
        label_x = cx + dc * cell * (0.55 + force * 0.15)
        label_y = cy + dr * cell * (0.55 + force * 0.15)

        # Color: verde = alto Q, rojo = bajo Q
        norm  = (q_vals[action_idx] - q_min) / q_range
        color = (
            int(255 * (1 - norm)),
            int(255 * norm),
            80,
            200,
        )

        surf = pygame.Surface((38, 14), pygame.SRCALPHA)
        surf.fill((0, 0, 0, 130))
        text = font.render(f"{q_vals[action_idx]:+.1f}", True, color[:3])
        surf.blit(text, (2, 1))
        screen.blit(surf, (int(label_x) - 19, int(label_y) - 7))


# ─────────────────────────────────────────────
#  Teclado para modo vs-human
# ─────────────────────────────────────────────

WASD_TO_ACTION = {
    # WASD → acción (dirección fuerza media = índice 1 de cada dirección)
    pygame.K_w: 1,    # norte  fuerza 2
    pygame.K_d: 7,    # este   fuerza 2
    pygame.K_s: 13,   # sur    fuerza 2
    pygame.K_a: 19,   # oeste  fuerza 2
    pygame.K_q: 4,    # NO fuerza 2
    pygame.K_e: 10,   # NE fuerza 2
    pygame.K_z: 22,   # SO fuerza 2
    pygame.K_c: 16,   # SE fuerza 2
}


# ─────────────────────────────────────────────
#  Loop principal de la demo
# ─────────────────────────────────────────────

def run_demo(args):
    print("=" * 55)
    print("  Canicas Bolivianas RL — Demo")
    print(f"  Agente : {args.agent.upper()}")
    print(f"  Nivel  : {args.level}")
    print(f"  Modo   : {'vs Humano' if args.vs_human else 'Autónomo'}")
    print(f"  Slow   : {'sí' if args.slow else 'no'}")
    print("=" * 55)

    # ── Entorno y renderer
    env      = MarbleEnv(level=args.level, render_mode="human", seed=args.seed)
    obs, _   = env.reset(seed=args.seed)
    obs_size = obs.shape[0]
    renderer = MarbleRenderer(env)

    # ── Agentes
    agent = load_agent(args.agent, obs_size, args.load)
    # Rival: siempre aleatorio en la demo (para no necesitar 2 checkpoints)
    rival_random = lambda: int(env.action_space.sample())

    renderer.set_training_state(
        episode     = 0,
        epsilon     = getattr(agent, "epsilon", 0.0),
        method_name = f"{agent.name} (demo)",
        reward_a1   = 0.0,
        reward_a2   = 0.0,
    )

    font_qval = pygame.font.SysFont("monospace", 10)

    # ── Estado de la demo
    episode       = 0
    step          = 0
    ep_reward     = [0.0, 0.0]
    paused        = False
    slow          = args.slow
    speed_delay   = 0.5 if slow else 0.05   # segundos entre turnos
    max_episodes  = args.episodes or 10**9
    human_action  = None   # para modo vs-human

    done = False
    running = True

    # Pantalla de bienvenida
    _draw_welcome(renderer.screen, renderer.font_m, renderer.font_s,
                  agent.name, args.level, args.vs_human)
    pygame.display.flip()
    time.sleep(1.5)

    while running and episode < max_episodes:

        # ── Eventos pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_s:
                    slow        = not slow
                    speed_delay = 0.5 if slow else 0.05
                elif event.key == pygame.K_r:
                    obs, _ = env.reset()
                    done   = False
                    step   = 0
                    ep_reward = [0.0, 0.0]
                elif event.key == pygame.K_RIGHT:
                    speed_delay = max(0.01, speed_delay - 0.05)
                elif event.key == pygame.K_LEFT:
                    speed_delay = min(2.0,  speed_delay + 0.05)
                # Modo vs-human: capturar tecla del jugador humano
                elif args.vs_human and event.key in WASD_TO_ACTION:
                    human_action = WASD_TO_ACTION[event.key]

        if not running:
            break
        if paused:
            renderer.draw({})
            _draw_paused(renderer.screen, renderer.font_l)
            pygame.display.flip()
            renderer.clock.tick(30)
            continue

        # ── Elegir acción
        cur = env.current_agent
        if cur == 0:
            # Agente entrenado: siempre greedy en la demo
            action = agent.act(obs, greedy=True)
        else:
            if args.vs_human and human_action is not None:
                action       = human_action
                human_action = None
            else:
                # Rival aleatorio (o esperar input del humano)
                if args.vs_human:
                    # Mostrar frame y esperar
                    renderer.draw({})
                    _draw_waiting_human(renderer.screen, renderer.font_m)
                    pygame.display.flip()
                    renderer.clock.tick(30)
                    continue
                else:
                    action = rival_random()

        # ── Step del entorno
        next_obs, reward, terminated, truncated, info = env.step(action)
        ep_reward[cur] += reward
        done = terminated or truncated
        step += 1

        # ── Render del frame
        renderer.push_reward(reward, cur)
        renderer.set_training_state(
            episode     = episode + 1,
            epsilon     = getattr(agent, "epsilon", 0.0),
            method_name = f"{agent.name} (demo)",
            reward_a1   = ep_reward[0],
            reward_a2   = ep_reward[1],
        )
        ok = renderer.draw(info["last_event"])
        if not ok:
            break

        # Overlay de Q-values
        if args.show_qvals:
            draw_qval_overlay(renderer.screen, agent, obs,
                              env, CFG["cell_size"], font_qval)
            pygame.display.flip()

        # Indicador de modo lento
        if slow:
            _draw_slow_indicator(renderer.screen, renderer.font_s, speed_delay)
            pygame.display.flip()

        obs = next_obs
        time.sleep(speed_delay)

        # ── Fin de episodio
        if done:
            episode    += 1
            winner      = info["last_event"].get("type", "")
            cap         = info["captured"]

            print(f"  Ep {episode:4d}  |  "
                  f"A1: r={ep_reward[0]:+.1f} cap={cap[0]}  |  "
                  f"A2: r={ep_reward[1]:+.1f} cap={cap[1]}  |  "
                  f"{'A1 GANA' if cap[0] > cap[1] else 'A2 GANA' if cap[1] > cap[0] else 'EMPATE'}  "
                  f"({step} pasos)")

            # Pantalla de resultado
            _draw_result(renderer.screen, renderer.font_l, renderer.font_m,
                         ep_reward, cap, env.n_balls)
            pygame.display.flip()
            time.sleep(1.8 if not slow else 0.5)

            # Reset
            obs, _    = env.reset()
            done      = False
            step      = 0
            ep_reward = [0.0, 0.0]
            renderer._total_reward = [0.0, 0.0]

    env.close()
    renderer.close()
    print(f"\n  Demo finalizada. Episodios jugados: {episode}")


# ─────────────────────────────────────────────
#  Pantallas superpuestas
# ─────────────────────────────────────────────

def _overlay(screen: pygame.Surface,
             alpha:  int = 160) -> pygame.Surface:
    """Crea un overlay semitransparente sobre la pantalla."""
    surf = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
    surf.fill((10, 8, 5, alpha))
    screen.blit(surf, (0, 0))
    return surf


def _draw_welcome(screen, font_m, font_s, agent_name, level, vs_human):
    _overlay(screen, 190)
    W, H = screen.get_size()
    lines = [
        ("CANICAS BOLIVIANAS RL", (235, 215, 170), font_m),
        ("",                       None,             font_s),
        (f"Agente: {agent_name}",  (90, 172, 207),  font_s),
        (f"Nivel:  {level}",       (90, 172, 207),  font_s),
        ("",                       None,             font_s),
        ("Controles:",             (180, 160, 120), font_s),
        ("  SPACE  pausar",        (140, 120, 90),  font_s),
        ("  S      modo lento",    (140, 120, 90),  font_s),
        ("  R      reiniciar",     (140, 120, 90),  font_s),
        ("  ESC    salir",         (140, 120, 90),  font_s),
    ]
    if vs_human:
        lines += [
            ("",                   None,             font_s),
            ("Tú controlas A2:",   (216, 120, 74),  font_s),
            ("  WASD + QE ZC",     (180, 100, 60),  font_s),
        ]
    total_h = len(lines) * 22
    y = H // 2 - total_h // 2
    for text, color, font in lines:
        if not text:
            y += 10
            continue
        surf = font.render(text, True, color or (100, 85, 65))
        screen.blit(surf, (W // 2 - surf.get_width() // 2, y))
        y += 22


def _draw_paused(screen, font_l):
    W, H = screen.get_size()
    surf = font_l.render("⏸  PAUSADO  —  SPACE para continuar",
                          True, (235, 215, 170))
    bg = pygame.Surface((surf.get_width() + 24, surf.get_height() + 12),
                         pygame.SRCALPHA)
    bg.fill((10, 8, 5, 190))
    x = W // 2 - (surf.get_width() + 24) // 2
    y = H - 60
    screen.blit(bg,   (x, y))
    screen.blit(surf, (x + 12, y + 6))


def _draw_slow_indicator(screen, font_s, delay):
    surf = font_s.render(f"SLOW  {delay:.2f}s/turno  ←→ velocidad",
                          True, (200, 180, 100))
    bg = pygame.Surface((surf.get_width() + 16, surf.get_height() + 8),
                         pygame.SRCALPHA)
    bg.fill((10, 8, 5, 170))
    screen.blit(bg,   (6, 6))
    screen.blit(surf, (14, 10))


def _draw_waiting_human(screen, font_m):
    W, H = screen.get_size()
    surf = font_m.render("Tu turno — WASD para mover", True, (216, 120, 74))
    bg = pygame.Surface((surf.get_width() + 20, surf.get_height() + 10),
                         pygame.SRCALPHA)
    bg.fill((10, 8, 5, 180))
    x = W // 2 - (surf.get_width() + 20) // 2
    y = H - 55
    screen.blit(bg,   (x, y))
    screen.blit(surf, (x + 10, y + 5))


def _draw_result(screen, font_l, font_m, ep_reward, captures, n_balls):
    _overlay(screen, 175)
    W, H = screen.get_size()

    if captures[0] > captures[1]:
        msg, color = "¡AGENTE 1 GANA!", (90, 210, 140)
    elif captures[1] > captures[0]:
        msg, color = "¡AGENTE 2 GANA!", (216, 120, 74)
    else:
        msg, color = "EMPATE", (200, 190, 150)

    title = font_l.render(msg, True, color)
    sub1  = font_m.render(
        f"A1:  recompensa {ep_reward[0]:+.1f}   capturas {captures[0]}/{n_balls}",
        True, (90, 172, 207)
    )
    sub2  = font_m.render(
        f"A2:  recompensa {ep_reward[1]:+.1f}   capturas {captures[1]}/{n_balls}",
        True, (216, 120, 74)
    )
    hint  = font_m.render("Siguiente episodio en un momento...", True, (100, 85, 65))

    for surf, dy in [(title, -60), (sub1, -15), (sub2, 15), (hint, 60)]:
        screen.blit(surf, (W // 2 - surf.get_width() // 2, H // 2 + dy))


# ─────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Demo visual — Canicas Bolivianas RL"
    )
    p.add_argument("--agent",
                   default="dqn",
                   choices=["qlearn", "sarsa", "dqn", "a2c"],
                   help="Tipo de agente a demostrar")
    p.add_argument("--level",
                   type=int, default=1, choices=[1, 2, 3],
                   help="Nivel de dificultad")
    p.add_argument("--load",
                   type=str, default="",
                   help="Ruta al checkpoint entrenado")
    p.add_argument("--slow",
                   action="store_true",
                   help="Pausa entre turnos para observar decisiones")
    p.add_argument("--show-qvals",
                   action="store_true",
                   help="Mostrar Q-values en el tablero")
    p.add_argument("--episodes",
                   type=int, default=0,
                   help="Número de episodios (0 = infinito)")
    p.add_argument("--vs-human",
                   action="store_true",
                   help="Tú controlas A2 con WASD")
    p.add_argument("--seed",
                   type=int, default=CFG["seed"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_demo(args)
