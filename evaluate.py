"""
evaluate.py  —  Canicas Bolivianas RL
Gráficas de entrenamiento, análisis de política aprendida y comparativas.

Funciones principales:
  plot_training_curves()    curvas de recompensa, win-rate y epsilon
  plot_qvalue_heatmap()     mapa de calor de Q-table sobre el tablero
  plot_action_distribution() distribución de acciones del actor (A2C)
  plot_agent_comparison()   comparativa de 3 agentes en el mismo nivel
  load_log()                carga un CSV de entrenamiento

Uso standalone:
  python evaluate.py --log logs/training_dqn_lvl1.csv
  python evaluate.py --compare --level 1
  python evaluate.py --heatmap --agent dqn --level 1 --load checkpoints/dqn_best_lvl1.pt
"""

import argparse
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")   # sin display (compatible con headless)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from typing import List, Dict, Optional

from config import CFG


# ─────────────────────────────────────────────
#  Paleta y estilo
# ─────────────────────────────────────────────

STYLE = {
    "bg":       "#1A1510",
    "panel":    "#2A2018",
    "a1_color": "#5AACDF",   # azul A1
    "a2_color": "#D8784A",   # terracota A2
    "win_color":"#5FC878",   # verde victorias
    "eps_color":"#D8C050",   # amarillo epsilon
    "loss_color":"#D87878",  # rojo pérdida
    "grid":     "#3A2E22",
    "text":     "#DCC8A0",
    "text_dim": "#7A6850",
}

plt.rcParams.update({
    "figure.facecolor":  STYLE["bg"],
    "axes.facecolor":    STYLE["panel"],
    "axes.edgecolor":    STYLE["grid"],
    "axes.labelcolor":   STYLE["text"],
    "text.color":        STYLE["text"],
    "xtick.color":       STYLE["text_dim"],
    "ytick.color":       STYLE["text_dim"],
    "grid.color":        STYLE["grid"],
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "lines.linewidth":   1.5,
    "font.family":       "monospace",
    "font.size":         9,
})


def _moving_avg(values: list, window: int = 50) -> np.ndarray:
    """Media móvil con ventana deslizante."""
    arr = np.array(values, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="same")


def _win_rate(winners: list, window: int = 100) -> np.ndarray:
    """Tasa de victorias como media móvil."""
    arr = np.array([1.0 if w == "A1" else 0.0 for w in winners])
    return _moving_avg(arr, window)


def _savefig(fig: plt.Figure, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ─────────────────────────────────────────────
#  Carga de logs
# ─────────────────────────────────────────────

def load_log(path: str) -> Dict[str, list]:
    """
    Carga un CSV de entrenamiento y retorna dict de listas.
    Compatible con TrainingLogger de train.py.
    """
    data: Dict[str, list] = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                data.setdefault(k, []).append(v)

    # Convertir columnas numéricas
    numeric = ["episode", "steps", "reward_a1", "reward_a2",
               "captured_a1", "captured_a2", "epsilon", "loss", "duration_s"]
    for col in numeric:
        if col in data:
            converted = []
            for v in data[col]:
                try:
                    converted.append(float(v))
                except (ValueError, TypeError):
                    converted.append(0.0)
            data[col] = converted

    return data


# ─────────────────────────────────────────────
#  Curvas de entrenamiento
# ─────────────────────────────────────────────

def plot_training_curves(logger=None,
                         log_path:   str = "",
                         agent_name: str = "Agente",
                         level:      int = 1,
                         save_dir:   str = "plots",
                         window:     int = 50) -> str:
    """
    Genera figura con 4 paneles:
      1. Recompensa acumulada A1 y A2 (media móvil)
      2. Tasa de victorias A1 (ventana 100 ep)
      3. Decaimiento de epsilon
      4. Pérdida (loss) si aplica

    Parámetros:
        logger   : instancia de TrainingLogger (si se llama desde train.py)
        log_path : ruta a CSV (si se llama standalone)
    """
    # Cargar datos
    if logger is not None:
        rewards_a1 = logger.rewards_a1()
        rewards_a2 = logger.rewards_a2()
        winners    = [r["winner"]  for r in logger.records]
        epsilons   = logger.epsilons()
        losses     = logger.losses()
    elif log_path:
        data       = load_log(log_path)
        rewards_a1 = data.get("reward_a1", [])
        rewards_a2 = data.get("reward_a2", [])
        winners    = data.get("winner",    [])
        epsilons   = data.get("epsilon",   [])
        losses     = data.get("loss",      [])
    else:
        raise ValueError("Debe pasar logger o log_path")

    n = len(rewards_a1)
    if n == 0:
        print("[evaluate] Sin datos para graficar.")
        return ""

    episodes = np.arange(1, n + 1)

    fig = plt.figure(figsize=(14, 9))
    fig.suptitle(
        f"Historia de Entrenamiento — {agent_name}  |  Nivel {level}  |  {n} episodios",
        fontsize=13, color=STYLE["text"], y=0.98
    )
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30)

    # ── Panel 1: Recompensa acumulada ─────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_title("Recompensa acumulada por episodio", fontsize=9)
    ax1.set_xlabel("Episodio")
    ax1.set_ylabel("Recompensa")

    r1_raw = np.array(rewards_a1)
    r2_raw = np.array(rewards_a2)
    r1_ma  = _moving_avg(rewards_a1, window)
    r2_ma  = _moving_avg(rewards_a2, window)

    ax1.fill_between(episodes, r1_raw, alpha=0.12, color=STYLE["a1_color"])
    ax1.fill_between(episodes, r2_raw, alpha=0.12, color=STYLE["a2_color"])
    ax1.plot(episodes, r1_ma, color=STYLE["a1_color"],
             label=f"A1 (media móvil {window}ep)", zorder=3)
    ax1.plot(episodes, r2_ma, color=STYLE["a2_color"],
             label=f"A2 rival", zorder=3, linestyle="--", alpha=0.7)
    ax1.axhline(0, color=STYLE["grid"], linewidth=0.8, alpha=0.6)
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(True)

    # ── Panel 2: Tasa de victorias ─────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_title("Tasa de victorias A1 (ventana 100 ep)", fontsize=9)
    ax2.set_xlabel("Episodio")
    ax2.set_ylabel("Win rate")
    ax2.set_ylim(-0.05, 1.05)

    wr = _win_rate(winners, window=100)
    ax2.fill_between(episodes, wr, alpha=0.20, color=STYLE["win_color"])
    ax2.plot(episodes, wr, color=STYLE["win_color"], label="Win rate A1")
    ax2.axhline(0.5, color=STYLE["text_dim"], linewidth=0.8,
                linestyle=":", alpha=0.7, label="50% (baseline)")

    # Marcar el máximo
    if len(wr) > 0:
        best_ep  = int(np.argmax(wr))
        best_val = wr[best_ep]
        ax2.scatter([episodes[best_ep]], [best_val],
                    color=STYLE["win_color"], s=50, zorder=5)
        ax2.annotate(f"{best_val*100:.0f}%",
                     xy=(episodes[best_ep], best_val),
                     xytext=(10, -15), textcoords="offset points",
                     color=STYLE["win_color"], fontsize=8)

    ax2.legend(fontsize=8)
    ax2.grid(True)

    # ── Panel 3: Decaimiento de epsilon ────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_title("Decaimiento de ε (exploración → explotación)", fontsize=9)
    ax3.set_xlabel("Episodio")
    ax3.set_ylabel("ε")
    ax3.set_ylim(-0.02, 1.05)

    eps_arr = np.array(epsilons)
    ax3.fill_between(episodes[:len(eps_arr)],
                     eps_arr, alpha=0.25, color=STYLE["eps_color"])
    ax3.plot(episodes[:len(eps_arr)], eps_arr,
             color=STYLE["eps_color"], label="ε actual")

    # Zonas coloreadas: exploración alta / media / baja
    ax3.axhspan(0.6, 1.05,  alpha=0.06, color=STYLE["a2_color"],
                label="Exploración alta (ε>0.6)")
    ax3.axhspan(0.25, 0.6,  alpha=0.06, color=STYLE["eps_color"])
    ax3.axhspan(-0.02, 0.25, alpha=0.06, color=STYLE["win_color"],
                label="Explotación (ε<0.25)")

    ax3.legend(fontsize=8)
    ax3.grid(True)

    # ── Panel 4: Pérdida (loss) ────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_title("Pérdida (loss) durante entrenamiento", fontsize=9)
    ax4.set_xlabel("Episodio")
    ax4.set_ylabel("Loss")

    valid_losses = [(i, v) for i, v in enumerate(losses) if v > 0]
    if valid_losses:
        eps_l, vals_l = zip(*valid_losses)
        eps_l  = np.array(eps_l) + 1
        vals_l = np.array(vals_l)
        loss_ma = _moving_avg(list(vals_l), min(window, len(vals_l)))

        ax4.fill_between(eps_l, vals_l, alpha=0.12, color=STYLE["loss_color"])
        ax4.plot(eps_l, vals_l,    color=STYLE["loss_color"],
                 alpha=0.30, linewidth=0.8, label="Loss crudo")
        ax4.plot(eps_l, loss_ma, color=STYLE["loss_color"],
                 linewidth=2.0, label=f"Media móvil {window}ep")
        ax4.legend(fontsize=8)
    else:
        ax4.text(0.5, 0.5, "Sin datos de loss\n(agente tabular)",
                 ha="center", va="center",
                 transform=ax4.transAxes,
                 color=STYLE["text_dim"], fontsize=10)

    ax4.grid(True)

    # ── Estadísticas finales como texto ───────────────────────────────────
    final_wr   = float(np.mean(_win_rate(winners, 100)[-100:])) if winners else 0.0
    final_r    = float(np.mean(rewards_a1[-100:])) if len(rewards_a1) >= 100 else 0.0
    stats_text = (
        f"Últimos 100 ep  |  win rate: {final_wr*100:.1f}%  |  "
        f"r̄ A1: {final_r:+.2f}  |  episodios totales: {n}"
    )
    fig.text(0.5, 0.01, stats_text, ha="center",
             fontsize=9, color=STYLE["text_dim"])

    # Guardar
    fname = f"training_{agent_name.lower().replace(' ', '_')}_lvl{level}.png"
    path  = os.path.join(save_dir, fname)
    return _savefig(fig, path)


# ─────────────────────────────────────────────
#  Heatmap de Q-table
# ─────────────────────────────────────────────

def plot_qvalue_heatmap(agent,
                        env,
                        save_dir: str = "plots") -> str:
    """
    Mapa de calor del tablero mostrando:
      - Color: valor máximo de Q en cada posición de la canica
      - Flecha: dirección de la acción óptima

    Solo para agentes tabulares (Q-Learning, SARSA) y DQN.
    """
    from marble_env import ACTION_TABLE
    N = env.N

    # Construir observación sintética: canica en (r,c), rival fijo en esquina
    q_max_grid  = np.zeros((N, N))
    best_dir    = np.zeros((N, N, 2))   # (dr, dc) de la mejor acción

    # Posición fija del rival y bolitas para la obs sintética
    rival_r, rival_c = N - 2, N - 2
    # Bolitas en posiciones fijas (simplificado para heatmap)
    fake_balls_own   = [[1, 1], [1, 3], [2, 2], [3, 1], [3, 3]]
    fake_balls_rival = [[N-2, N-2], [N-2, N-4], [N-3, N-3], [N-4, N-2], [N-4, N-4]]

    for r in range(1, N - 1):
        for c in range(1, N - 1):
            if env.grid[r, c] not in (0, 1):   # solo DIRT y HOLE
                continue

            # Construir obs sintética
            obs_parts = [r / N, c / N,                   # pos canica agente
                         rival_r / N, rival_c / N]       # pos canica rival
            for br, bc in fake_balls_own:
                obs_parts.extend([br / N, bc / N])
            for br, bc in fake_balls_rival:
                obs_parts.extend([br / N, bc / N])
            obs_parts.extend([0.0, 0.0])                 # capturas

            obs = np.array(obs_parts, dtype=np.float32)

            # Obtener valores Q
            if hasattr(agent, "q_values"):
                q_vals = agent.q_values(obs)
            else:
                continue

            best_a    = int(np.argmax(q_vals))
            q_max_grid[r, c] = float(np.max(q_vals))

            direction, _ = ACTION_TABLE[best_a]
            best_dir[r, c, 0] = direction[0]   # dc
            best_dir[r, c, 1] = direction[1]   # dr

    # ── Figura
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(STYLE["bg"])
    ax.set_facecolor(STYLE["panel"])
    ax.set_title(f"Mapa Q-value — {agent.name}  |  Nivel {env.level}",
                 color=STYLE["text"], fontsize=11)

    # Heatmap del valor Q máximo
    masked = np.ma.masked_where(q_max_grid == 0, q_max_grid)
    im = ax.imshow(masked, cmap="RdYlGn", aspect="equal",
                   origin="upper",
                   vmin=float(np.percentile(q_max_grid[q_max_grid != 0], 5))
                        if np.any(q_max_grid != 0) else -1,
                   vmax=float(np.percentile(q_max_grid[q_max_grid != 0], 95))
                        if np.any(q_max_grid != 0) else 1)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 label="max Q(s,a)")

    # Flechas de dirección óptima
    scale = 0.30
    for r in range(1, N - 1):
        for c in range(1, N - 1):
            dc = best_dir[r, c, 0]
            dr = best_dir[r, c, 1]
            if dc == 0 and dr == 0:
                continue
            ax.annotate("",
                xy=(c + dc * scale, r + dr * scale),
                xytext=(c, r),
                arrowprops=dict(
                    arrowstyle="->",
                    color="white",
                    lw=0.8,
                    mutation_scale=8,
                )
            )

    # Marcar hoyo central
    hc = N // 2
    ax.add_patch(plt.Circle((hc, hc), 0.4,
                             color="#1D9E75", zorder=5))
    ax.text(hc, hc, "H", ha="center", va="center",
            fontsize=8, color="white", zorder=6)

    ax.set_xticks(range(N))
    ax.set_yticks(range(N))
    ax.set_xticklabels(range(N), fontsize=7)
    ax.set_yticklabels(range(N), fontsize=7)
    ax.grid(True, color=STYLE["grid"], linewidth=0.5)

    fname = f"qheatmap_{agent.name.lower().replace(' ', '_')}_lvl{env.level}.png"
    path  = os.path.join(save_dir, fname)
    return _savefig(fig, path)


# ─────────────────────────────────────────────
#  Distribución de acciones A2C
# ─────────────────────────────────────────────

def plot_action_distribution(agent,
                              env,
                              save_dir: str = "plots") -> str:
    """
    Para A2CAgent: muestra la distribución de probabilidad de acciones
    promediada por fila del tablero (8 gráficas de barras polares).
    """
    from marble_env import ACTION_TABLE, DIRECTIONS, FORCES

    if not hasattr(agent, "action_probs"):
        print("[evaluate] plot_action_distribution requiere A2CAgent")
        return ""

    N    = env.N
    rows = N - 2   # filas jugables

    fig, axes = plt.subplots(2, rows // 2 + (rows % 2),
                             figsize=(14, 6),
                             subplot_kw={"projection": "polar"})
    fig.suptitle(
        f"Distribución de acciones A2C por fila  |  Nivel {env.level}",
        fontsize=11, color=STYLE["text"]
    )
    axes_flat = axes.flatten()

    dir_labels = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"]
    colors_f   = ["#5AACDF", "#7ABCEF", "#9ACCFF"]   # fuerza 1, 2, 3

    for row_idx, r in enumerate(range(1, N - 1)):
        ax = axes_flat[row_idx]
        ax.set_facecolor(STYLE["panel"])

        # Promedio de probabilidades de esa fila
        probs_sum = np.zeros(len(ACTION_TABLE))
        count     = 0
        for c in range(1, N - 1):
            obs_parts = [r / N, c / N,
                         (N - 2) / N, (N - 2) / N]
            for _ in range(5): obs_parts.extend([0.5, 0.5])   # bolitas dummy
            for _ in range(5): obs_parts.extend([0.5, 0.5])
            obs_parts.extend([0.0, 0.0])
            obs = np.array(obs_parts[:env.observation_space.shape[0]],
                           dtype=np.float32)
            probs_sum += agent.action_probs(obs)
            count     += 1

        probs_avg = probs_sum / max(count, 1)

        # Agrupar por dirección (sumar las 3 fuerzas)
        dir_probs = np.zeros(8)
        for i, (direction, force) in enumerate(ACTION_TABLE):
            dir_idx = DIRECTIONS.index(direction)
            dir_probs[dir_idx] += probs_avg[i]

        # Gráfica polar
        angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        angles = np.roll(angles, 2)   # rotar para que Norte quede arriba

        ax.bar(angles, dir_probs, width=0.7,
               color=STYLE["a1_color"], alpha=0.8, zorder=3)
        ax.set_xticks(angles)
        ax.set_xticklabels(dir_labels, fontsize=7, color=STYLE["text"])
        ax.set_yticks([])
        ax.set_title(f"Fila {r}", fontsize=8, color=STYLE["text_dim"], pad=3)
        ax.spines["polar"].set_color(STYLE["grid"])
        ax.grid(color=STYLE["grid"], linewidth=0.5)

    # Ocultar ejes sobrantes
    for ax in axes_flat[rows:]:
        ax.set_visible(False)

    fname = f"action_dist_a2c_lvl{env.level}.png"
    path  = os.path.join(save_dir, fname)
    return _savefig(fig, path)


# ─────────────────────────────────────────────
#  Comparativa de 3 agentes
# ─────────────────────────────────────────────

def plot_agent_comparison(log_paths:   Dict[str, str],
                          level:       int = 1,
                          save_dir:    str = "plots",
                          window:      int = 50) -> str:
    """
    Compara múltiples agentes en el mismo nivel.

    Parámetros:
        log_paths : dict {nombre_agente: ruta_csv}
                    ej. {"Q-Learning": "logs/training_q-learning_lvl1.csv",
                         "DQN":        "logs/training_dqn_lvl1.csv"}
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Comparativa de agentes  |  Nivel {level}",
        fontsize=12, color=STYLE["text"]
    )

    palette = [STYLE["a1_color"], STYLE["a2_color"],
               STYLE["win_color"], "#D8A878", "#A878D8"]

    legends_r, legends_w, legends_e = [], [], []

    for idx, (name, path) in enumerate(log_paths.items()):
        if not os.path.exists(path):
            print(f"[evaluate] No encontrado: {path}")
            continue

        data    = load_log(path)
        r_a1    = data.get("reward_a1", [])
        winners = data.get("winner",    [])
        eps     = data.get("epsilon",   [])
        n       = len(r_a1)
        episodes = np.arange(1, n + 1)
        color    = palette[idx % len(palette)]

        # Recompensa
        ma = _moving_avg(r_a1, window)
        axes[0].plot(episodes, ma, color=color, label=name)
        axes[0].fill_between(episodes, ma, alpha=0.10, color=color)

        # Win rate
        wr = _win_rate(winners, 100)
        axes[1].plot(episodes, wr, color=color, label=name)

        # Epsilon
        eps_arr = np.array(eps)
        axes[2].plot(episodes[:len(eps_arr)], eps_arr, color=color, label=name)

        legends_r.append(mpatches.Patch(color=color, label=name))

    titles  = ["Recompensa A1 (media móvil)", "Win rate A1", "Epsilon ε"]
    ylabels = ["Recompensa", "Win rate", "ε"]
    for ax, title, ylabel in zip(axes, titles, ylabels):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Episodio")
        ax.set_ylabel(ylabel)
        ax.legend(handles=legends_r, fontsize=8)
        ax.grid(True)
        ax.axhline(0 if "Recomp" in title else 0.5,
                   color=STYLE["grid"], linewidth=0.8, alpha=0.6)

    axes[1].set_ylim(-0.05, 1.05)
    axes[2].set_ylim(-0.02, 1.05)

    fname = f"agent_comparison_lvl{level}.png"
    path  = os.path.join(save_dir, fname)
    return _savefig(fig, path)


# ─────────────────────────────────────────────
#  CLI standalone
# ─────────────────────────────────────────────
def _os_listdir(path):
    try:
        return os.listdir(path)
    except FileNotFoundError:
        return []
    
def parse_args():
    p = argparse.ArgumentParser(description="Evaluación y gráficas RL — Canicas")
    p.add_argument("--log",     type=str, default="",
                   help="Ruta al CSV de entrenamiento")
    p.add_argument("--agent",   type=str, default="dqn",
                   choices=["qlearn", "sarsa", "dqn", "a2c"],
                   help="Agente para heatmap/distribución")
    p.add_argument("--level",   type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--load",    type=str, default="",
                   help="Checkpoint del agente para heatmap")
    p.add_argument("--heatmap", action="store_true",
                   help="Generar heatmap Q-value")
    p.add_argument("--action-dist", action="store_true",
                   help="Generar distribución de acciones A2C")
    p.add_argument("--compare", action="store_true",
                   help="Comparativa automática de agentes en logs/")
    p.add_argument("--save-dir", type=str, default=CFG["plots_dir"])
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)

    # Curvas de entrenamiento desde CSV
    if args.log:
        agent_name = args.agent.upper()
        path = plot_training_curves(
            log_path   = args.log,
            agent_name = agent_name,
            level      = args.level,
            save_dir   = args.save_dir,
        )
        print(f"Curvas guardadas: {path}")

    # Heatmap Q-value
    if args.heatmap and args.load:
        import os as _os
        _os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        _os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame; pygame.init()

        from marble_env import MarbleEnv
        from train import make_agent

        env   = MarbleEnv(level=args.level, render_mode=None)
        env.reset()
        agent = make_agent(args.agent, env.observation_space.shape[0])
        agent.load(args.load)
        path  = plot_qvalue_heatmap(agent, env, args.save_dir)
        print(f"Heatmap guardado: {path}")
        env.close()

    # Distribución de acciones A2C
    if args.action_dist and args.load:
        import os as _os
        _os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        _os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        import pygame; pygame.init()

        from marble_env import MarbleEnv
        from agent_a2c import A2CAgent

        env   = MarbleEnv(level=args.level, render_mode=None)
        env.reset()
        agent = A2CAgent(env.observation_space.shape[0])
        agent.load(args.load)
        path  = plot_action_distribution(agent, env, args.save_dir)
        print(f"Distribución acciones guardada: {path}")
        env.close()

    # Comparativa automática
    if args.compare:
        log_dir   = "logs"
        log_paths = {}
        for fname in _os_listdir(log_dir):
            if fname.endswith(f"_lvl{args.level}.csv"):
                name = fname.replace("training_", "").replace(f"_lvl{args.level}.csv", "")
                log_paths[name.upper()] = os.path.join(log_dir, fname)
        if log_paths:
            path = plot_agent_comparison(log_paths, args.level, args.save_dir)
            print(f"Comparativa guardada: {path}")
        else:
            print(f"No se encontraron logs para nivel {args.level} en {log_dir}/")



