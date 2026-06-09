"""
config.py  —  Canicas Bolivianas RL
Todos los hiperparámetros y constantes del proyecto en un solo lugar.
Importar con:  from config import CFG
"""

CFG = {
    # ── Entorno ────────────────────────────────────────────────────────
    "default_level":      1,
    "max_steps_per_ep":   300,
    "cell_size":          56,        # píxeles por celda en el tablero
    "fps_human":          60,
    "fps_training":       0,         # 0 = sin límite (headless)

    # ── Ventana pygame ─────────────────────────────────────────────────
    "hud_width":          220,       # panel lateral de info
    "window_title":       "Canicas Bolivianas — RL Multiagente",

    # ── Colores HUD ────────────────────────────────────────────────────
    "hud_bg":             (18,  15,  12),
    "hud_text":           (220, 200, 160),
    "hud_accent_a1":      (90,  172, 207),
    "hud_accent_a2":      (216, 120,  74),
    "hud_dim":            (110,  95,  75),

    # ── Q-Learning / SARSA ─────────────────────────────────────────────
    "ql_alpha":           0.1,       # tasa de aprendizaje
    "ql_gamma":           0.95,      # factor de descuento
    "ql_epsilon_start":   1.0,
    "ql_epsilon_min":     0.05,
    "ql_epsilon_decay":   0.995,     # por episodio

    # ── DQN ────────────────────────────────────────────────────────────
    "dqn_lr":             1e-3,
    "dqn_gamma":          0.95,
    "dqn_epsilon_start":  1.0,
    "dqn_epsilon_min":    0.05,
    "dqn_epsilon_decay":  0.997,
    "dqn_batch_size":     64,
    "dqn_buffer_size":    10_000,
    "dqn_target_update":  200,       # pasos entre actualizaciones target
    "dqn_hidden":         [128, 64], # capas ocultas de la red Q
    "dqn_selfplay_swap":  500,       # episodios entre swap del rival frozen

    # ── A2C ────────────────────────────────────────────────────────────
    "a2c_lr":             3e-4,
    "a2c_gamma":          0.95,
    "a2c_gae_lambda":     0.95,
    "a2c_entropy_coef":   0.01,
    "a2c_value_coef":     0.5,
    "a2c_max_grad_norm":  0.5,
    "a2c_n_steps":        5,         # pasos antes de actualizar
    "a2c_hidden":         128,

    # ── Entrenamiento general ──────────────────────────────────────────
    "train_episodes":     3_000,
    "eval_interval":      100,       # evaluar cada N episodios
    "eval_episodes":      20,        # episodios de evaluación
    "save_interval":      500,
    "seed":               42,

    # ── Rutas ──────────────────────────────────────────────────────────
    "checkpoint_dir":     "checkpoints",
    "plots_dir":          "plots",
}
