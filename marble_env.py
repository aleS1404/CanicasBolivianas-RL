"""
marble_env.py  —  Canicas Bolivianas RL
Entorno Gymnasium para el juego de canicas bolivianas con 2 agentes.

Estructura del tablero:
  - Cuadrícula N×N (por defecto 10×10)
  - Hoyo central en (N//2, N//2)
  - Bordes tipo EDGE (fuera del tablero)
  - Bolitas de cada equipo distribuidas simétricamente al inicio

Turnos: A1 → A2 → A1 … (turno alternado)
Acciones: 8 direcciones × 3 fuerzas = 24 acciones discretas

Componentes RL:
  Agente        : el jugador activo en cada turno (A1 o A2)
  Entorno       : tablero + posiciones de todas las piezas
  Estado (obs)  : vector de 22 floats normalizados [0,1]
  Acción        : int en [0, 23]  →  (dirección, fuerza)
  Recompensa    : tabla de 7 eventos (ver REWARD_TABLE)
  Política      : ε-greedy (implementada en los agentes)
  Función valor : Q(s,a) — tabular o red neuronal según agente
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any, List

# ─────────────────────────────────────────────
#  Constantes del entorno
# ─────────────────────────────────────────────

# Tipos de celda
CELL_DIRT  = 0   # zona de juego normal
CELL_HOLE  = 1   # hoyo central (meta)
CELL_EDGE  = 2   # borde muerto (fuera del tablero)
CELL_ROCK  = 3   # obstáculo (nivel 2 y 3)

# Tabla de recompensas
REWARD_TABLE = {
    "capture_rival_ball":   +5.0,   # bolita rival cae al hoyo
    "own_ball_in_hole":     -3.0,   # autogol: propia al hoyo
    "expel_rival_ball":     +2.0,   # bolita rival sale del tablero
    "lose_own_ball":        -2.0,   # propia sale del tablero
    "collision_no_capture": +0.3,   # golpe sin captura
    "no_collision":         -0.1,   # turno sin ningún golpe
    "win_game":             +10.0,  # capturar todas las bolitas rivales
    "lose_game":            -10.0,  # perder todas las propias bolitas
}

# Tabla de acciones: (delta_col, delta_row, fuerza_pasos)
# 8 direcciones × 3 fuerzas = 24 acciones
DIRECTIONS = [
    ( 0, -1),   # norte
    ( 1, -1),   # noreste
    ( 1,  0),   # este
    ( 1,  1),   # sureste
    ( 0,  1),   # sur
    (-1,  1),   # suroeste
    (-1,  0),   # oeste
    (-1, -1),   # noroeste
]
FORCES = [1, 2, 3]   # pasos que avanza la canica


def _build_action_table() -> List[Tuple[Tuple[int, int], int]]:
    """Construye las 24 acciones (dirección, fuerza)."""
    table = []
    for direction in DIRECTIONS:
        for force in FORCES:
            table.append((direction, force))
    return table


ACTION_TABLE = _build_action_table()   # 24 entradas


# ─────────────────────────────────────────────
#  Configuración por nivel
# ─────────────────────────────────────────────

LEVEL_CONFIG = {
    1: {
        "grid_size":     10,
        "n_balls":        5,
        "rocks":         [],         # sin obstáculos
        "friction":      0.0,        # canica recorre exactamente 'fuerza' pasos
        "wind_enabled":  False,
        "description":   "10×10, 5 bolitas, sin obstáculos — ideal para Q-learning",
    },
    2: {
        "grid_size":     12,
        "n_balls":        8,
        "rocks":         "auto_2",   # 2 rocas fijas auto-generadas
        "friction":      0.0,
        "wind_enabled":  False,
        "description":   "12×12, 8 bolitas, 2 rocas fijas — requiere DQN",
    },
    3: {
        "grid_size":     14,
        "n_balls":       10,
        "rocks":         "auto_4",   # 4 rocas, algunas móviles
        "friction":      0.0,
        "wind_enabled":  True,       # desvío aleatorio ±1 celda
        "description":   "14×14, 10 bolitas, rocas móviles, viento — solo A2C",
    },
}


# ─────────────────────────────────────────────
#  Clase principal del entorno
# ─────────────────────────────────────────────

class MarbleEnv(gym.Env):
    """
    Entorno Gymnasium para Canicas Bolivianas (2 agentes, turnos alternados).

    observation_space : Box(22,) float32 normalizada [0,1]
    action_space      : Discrete(24)

    Convención de agentes:
        agent_id = 0  →  Agente 1 (A1)
        agent_id = 1  →  Agente 2 (A2)

    El entorno maneja el turno internamente.
    Desde el exterior, cada llamada a step() avanza el turno del agente activo.
    El agente activo se expone en `env.current_agent`.

    Modo de uso básico (self-play):
        obs, info = env.reset()
        while True:
            action = agent[env.current_agent].act(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    # ── Init ──────────────────────────────────────────────────────────────

    def __init__(self,
                 level: int = 1,
                 render_mode: Optional[str] = None,
                 max_steps: int = 300,
                 seed: Optional[int] = None):
        """
        Parámetros:
            level       : 1, 2 o 3 (ver LEVEL_CONFIG)
            render_mode : "human" para pygame, None para headless
            max_steps   : pasos máximos antes de truncar el episodio
            seed        : semilla para reproducibilidad
        """
        super().__init__()

        assert level in LEVEL_CONFIG, f"Nivel debe ser 1, 2 o 3. Recibido: {level}"
        self.level       = level
        self.cfg         = LEVEL_CONFIG[level]
        self.N           = self.cfg["grid_size"]
        self.n_balls     = self.cfg["n_balls"]
        self.max_steps   = max_steps
        self.render_mode = render_mode

        # Semilla
        self._rng = np.random.default_rng(seed)

        # Espacios de observación y acción
        # Obs: pos canica A1 (x,y) + pos canica A2 (x,y)
        #    + pos n_balls A1 (x,y cada una)
        #    + pos n_balls A2 (x,y cada una)
        #    + bolitas capturadas A1 (1) + bolitas capturadas A2 (1)
        # Total para nivel 1 (5 bolitas): 2+2+10+10+1+1 = 26 dims
        # Se normaliza a [0,1] dividiendo por (N-1)
        obs_size = 4 + 2 * self.n_balls * 2 + 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(obs_size,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(len(ACTION_TABLE))  # 24

        # Renderer (se inicializa en primer render())
        self._renderer = None

        # Estado interno (inicializado en reset())
        self._grid            = None    # np.ndarray (N,N) tipo de celda
        self._marble_pos      = None    # {0: [r,c], 1: [r,c]}  canicas disparadoras
        self._balls           = None    # {0: list[[r,c]|None], 1: list[[r,c]|None]}
        self._captured        = None    # {0: int, 1: int}  bolitas capturadas
        self._current_agent   = 0
        self._step_count      = 0
        self._rocks_pos       = []      # lista de [r,c] para nivel 2+
        self._last_event      = {}      # info del último step para renderer

    # ── Propiedades públicas ───────────────────────────────────────────────

    @property
    def current_agent(self) -> int:
        """0 = A1, 1 = A2. Indica quién debe jugar."""
        return self._current_agent

    @property
    def grid(self) -> np.ndarray:
        return self._grid

    @property
    def marble_positions(self) -> Dict[int, List[int]]:
        return self._marble_pos

    @property
    def ball_positions(self) -> Dict[int, List]:
        return self._balls

    @property
    def captured_count(self) -> Dict[int, int]:
        return self._captured

    # ── Reset ─────────────────────────────────────────────────────────────

    def reset(self,
              seed: Optional[int] = None,
              options: Optional[Dict] = None
              ) -> Tuple[np.ndarray, Dict]:

        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        N = self.N
        self._step_count    = 0
        self._current_agent = 0
        self._last_event    = {"type": "reset"}

        # ── Construir grid
        self._grid = np.full((N, N), CELL_DIRT, dtype=np.int8)

        # Borde exterior
        self._grid[0, :]  = CELL_EDGE
        self._grid[-1, :] = CELL_EDGE
        self._grid[:, 0]  = CELL_EDGE
        self._grid[:, -1] = CELL_EDGE

        # Hoyo central
        hc = N // 2
        self._grid[hc, hc] = CELL_HOLE

        # Rocas
        self._rocks_pos = self._place_rocks()
        for r, c in self._rocks_pos:
            self._grid[r, c] = CELL_ROCK

        # ── Posiciones iniciales de canicas disparadoras
        # A1 arriba-izquierda, A2 abajo-derecha
        self._marble_pos = {
            0: [1, 1],
            1: [N - 2, N - 2],
        }

        # ── Bolitas iniciales
        self._balls    = {0: [], 1: []}
        self._captured = {0: 0,  1: 0}
        self._place_initial_balls()

        return self._get_obs(), self._get_info()

    # ── Step ──────────────────────────────────────────────────────────────

    def step(self, action: int
             ) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Ejecuta la acción del agente activo y avanza el turno.

        Retorna:
            obs         : nueva observación (desde la perspectiva del PRÓXIMO agente)
            reward      : recompensa para el agente que ACABA de jugar
            terminated  : True si el juego terminó (victoria/derrota)
            truncated   : True si se alcanzó max_steps
            info        : dict con detalles del evento
        """
        assert self.action_space.contains(action), f"Acción inválida: {action}"
        self._step_count += 1

        agent_id   = self._current_agent
        rival_id   = 1 - agent_id
        direction, force = ACTION_TABLE[action]

        # ── Mover la canica disparadora
        trajectory = self._compute_trajectory(
            start=self._marble_pos[agent_id],
            direction=direction,
            force=force,
        )
        new_pos = trajectory[-1]
        self._marble_pos[agent_id] = new_pos

        # ── Detectar colisiones y calcular recompensa
        reward, event_type = self._resolve_collisions(
            agent_id, rival_id, new_pos, trajectory
        )

        # ── Viento (nivel 3): puede desplazar bolitas aleatoriamente
        if self.cfg["wind_enabled"]:
            self._apply_wind(agent_id)

        # ── Verificar condición de fin de juego
        terminated = False
        if self._captured[agent_id] >= self.n_balls:
            reward     += REWARD_TABLE["win_game"]
            terminated  = True
            event_type  = "win"
        elif len([b for b in self._balls[agent_id] if b is not None]) == 0:
            reward     += REWARD_TABLE["lose_game"]
            terminated  = True
            event_type  = "lose"

        # ── Guardar evento para renderer
        self._last_event = {
            "type":       event_type,
            "agent":      agent_id,
            "trajectory": trajectory,
            "reward":     reward,
        }

        # ── Cambiar turno
        self._current_agent = rival_id

        truncated = (self._step_count >= self.max_steps) and not terminated

        return (self._get_obs(),
                reward,
                terminated,
                truncated,
                self._get_info())

    # ── Observación ───────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        """
        Construye el vector de observación del agente activo.
        Todo normalizado a [0,1].

        Estructura (nivel 1, n_balls=5):
          [0:2]   posición canica agente activo  (row/N, col/N)
          [2:4]   posición canica rival           (row/N, col/N)
          [4:14]  posiciones 5 bolitas propias    (−1/N si capturada)
          [14:24] posiciones 5 bolitas rivales    (−1/N si capturada)
          [24]    bolitas propias capturadas / n_balls
          [25]    bolitas rivales capturadas / n_balls
        """
        N      = self.N
        agent  = self._current_agent
        rival  = 1 - agent
        obs    = []

        # Canica disparadora propia y rival
        obs.extend([self._marble_pos[agent][0] / N,
                    self._marble_pos[agent][1] / N])
        obs.extend([self._marble_pos[rival][0] / N,
                    self._marble_pos[rival][1] / N])

        # Bolitas propias
        for ball in self._balls[agent]:
            if ball is not None:
                obs.extend([ball[0] / N, ball[1] / N])
            else:
                obs.extend([-1.0 / N, -1.0 / N])   # capturada

        # Bolitas rivales
        for ball in self._balls[rival]:
            if ball is not None:
                obs.extend([ball[0] / N, ball[1] / N])
            else:
                obs.extend([-1.0 / N, -1.0 / N])

        # Conteo de capturas normalizado
        obs.append(self._captured[agent] / self.n_balls)
        obs.append(self._captured[rival] / self.n_balls)

        return np.array(obs, dtype=np.float32)

    def _get_info(self) -> Dict:
        return {
            "step":          self._step_count,
            "current_agent": self._current_agent,
            "captured":      dict(self._captured),
            "balls_alive":   {k: sum(1 for b in v if b is not None)
                              for k, v in self._balls.items()},
            "last_event":    self._last_event,
        }

    # ── Lógica de movimiento ───────────────────────────────────────────────

    def _compute_trajectory(self,
                             start: List[int],
                             direction: Tuple[int, int],
                             force: int
                             ) -> List[List[int]]:
        """
        Calcula la trayectoria de la canica paso a paso.
        Se detiene si golpea un EDGE o ROCK.
        Rebota en el borde interno del tablero (una celda antes de EDGE).

        Retorna lista de posiciones [row, col] visitadas (incluye start).
        """
        trajectory = [list(start)]
        r, c   = start
        dr, dc = direction[1], direction[0]   # (col_delta, row_delta)
        N      = self.N

        for _ in range(force):
            nr, nc = r + dr, c + dc

            # Borde del tablero: rebote simple (invertir dirección)
            if not (0 < nr < N - 1 and 0 < nc < N - 1):
                dr, dc = -dr, -dc
                nr, nc = r + dr, c + dc
                if not (0 < nr < N - 1 and 0 < nc < N - 1):
                    break   # doble borde → se queda

            # Roca: rebote
            if self._grid[nr, nc] == CELL_ROCK:
                dr, dc = -dr, -dc
                nr, nc = r + dr, c + dc
                if not (0 < nr < N - 1 and 0 < nc < N - 1):
                    break
                if self._grid[nr, nc] == CELL_ROCK:
                    break

            r, c = nr, nc
            trajectory.append([r, c])

        return trajectory

    def _resolve_collisions(self,
                             agent_id: int,
                             rival_id: int,
                             marble_pos: List[int],
                             trajectory: List[List[int]]
                             ) -> Tuple[float, str]:
        """
        Detecta si la trayectoria de la canica toca bolitas y las mueve.
        Aplica la tabla de recompensas.

        Retorna (recompensa_total, tipo_evento_principal).
        """
        reward      = 0.0
        event_type  = "no_collision"
        any_hit     = False

        # Todas las posiciones de la trayectoria (menos el punto de partida)
        traj_set = set(tuple(p) for p in trajectory[1:])

        # Verificar bolitas propias
        for i, ball in enumerate(self._balls[agent_id]):
            if ball is None:
                continue
            if tuple(ball) in traj_set:
                any_hit = True
                new_ball_pos = self._push_ball(ball,
                                               trajectory,
                                               agent_id)
                self._balls[agent_id][i] = new_ball_pos
                if new_ball_pos is None:
                    reward     += REWARD_TABLE["own_ball_in_hole"]
                    event_type  = "own_ball_in_hole"
                    self._captured[agent_id] -= 1   # no cuenta para el agente
                else:
                    event_type = "collision_no_capture"
                    reward    += REWARD_TABLE["collision_no_capture"]

        # Verificar bolitas rivales
        for i, ball in enumerate(self._balls[rival_id]):
            if ball is None:
                continue
            if tuple(ball) in traj_set:
                any_hit = True
                new_ball_pos = self._push_ball(ball,
                                               trajectory,
                                               agent_id)
                self._balls[rival_id][i] = new_ball_pos
                if new_ball_pos is None:
                    # Cayó en hoyo → captura del agente activo
                    reward     += REWARD_TABLE["capture_rival_ball"]
                    event_type  = "capture_rival_ball"
                    self._captured[agent_id] += 1
                else:
                    # Verificar si salió del tablero
                    r, c = new_ball_pos
                    if self._grid[r, c] == CELL_EDGE:
                        self._balls[rival_id][i] = None
                        reward     += REWARD_TABLE["expel_rival_ball"]
                        event_type  = "expel_rival_ball"
                    else:
                        event_type = "collision_no_capture"
                        reward    += REWARD_TABLE["collision_no_capture"]

        if not any_hit:
            reward    += REWARD_TABLE["no_collision"]
            event_type = "no_collision"

        return reward, event_type

    def _push_ball(self,
                   ball_pos: List[int],
                   trajectory: List[List[int]],
                   agent_id: int
                   ) -> Optional[List[int]]:
        """
        Empuja una bolita en la dirección de la trayectoria de la canica.
        Si cae en HOLE → retorna None (capturada).
        Si sale del tablero → retorna la posición del borde (se maneja arriba).
        """
        if len(trajectory) < 2:
            return ball_pos

        # Dirección general de la trayectoria
        last  = trajectory[-1]
        prev  = trajectory[-2]
        dr = last[0] - prev[0]
        dc = last[1] - prev[1]

        # Normalizar dirección
        if dr != 0: dr = dr // abs(dr)
        if dc != 0: dc = dc // abs(dc)

        nr = ball_pos[0] + dr
        nc = ball_pos[1] + dc
        N  = self.N

        # ¿Cayó en el hoyo?
        if 0 <= nr < N and 0 <= nc < N:
            if self._grid[nr, nc] == CELL_HOLE:
                return None   # capturada

        # ¿Dentro del tablero jugable?
        if 1 <= nr <= N - 2 and 1 <= nc <= N - 2:
            if self._grid[nr, nc] != CELL_ROCK:
                return [nr, nc]

        # Fuera del tablero → marca el borde
        return [max(0, min(N - 1, nr)),
                max(0, min(N - 1, nc))]

    # ── Viento (nivel 3) ───────────────────────────────────────────────────

    def _apply_wind(self, agent_id: int) -> None:
        """Desplaza aleatoriamente ±1 celda algunas bolitas del rival."""
        rival_id = 1 - agent_id
        for i, ball in enumerate(self._balls[rival_id]):
            if ball is None:
                continue
            if self._rng.random() < 0.25:   # 25% de chance por bolita
                dr = int(self._rng.integers(-1, 2))
                dc = int(self._rng.integers(-1, 2))
                nr, nc = ball[0] + dr, ball[1] + dc
                N = self.N
                if 1 <= nr <= N - 2 and 1 <= nc <= N - 2:
                    if self._grid[nr, nc] == CELL_DIRT:
                        self._balls[rival_id][i] = [nr, nc]

    # ── Helpers de inicialización ──────────────────────────────────────────

    def _place_rocks(self) -> List[List[int]]:
        """Genera posiciones de rocas según el nivel."""
        rocks = []
        rocks_cfg = self.cfg["rocks"]
        if rocks_cfg == []:
            return rocks

        N  = self.N
        hc = N // 2

        if rocks_cfg == "auto_2":
            candidates = [
                [hc - 2, hc + 2],
                [hc + 2, hc - 2],
                [hc - 3, hc - 3],
                [hc + 3, hc + 3],
            ]
            rocks = candidates[:2]

        elif rocks_cfg == "auto_4":
            candidates = [
                [hc - 2, hc + 3],
                [hc + 2, hc - 3],
                [hc - 3, hc - 2],
                [hc + 3, hc + 2],
            ]
            rocks = candidates[:4]

        return rocks

    def _place_initial_balls(self) -> None:
        """
        Coloca las bolitas iniciales simétricamente en el tablero.
        A1 ocupa el cuadrante superior-izquierdo.
        A2 ocupa el cuadrante inferior-derecho.
        """
        N    = self.N
        hc   = N // 2
        rng  = self._rng
        occupied = set()
        occupied.add(tuple(self._marble_pos[0]))
        occupied.add(tuple(self._marble_pos[1]))
        occupied.add((hc, hc))   # hoyo

        # Zona A1: filas 1..hc-1, cols 1..hc-1
        # Zona A2: filas hc+1..N-2, cols hc+1..N-2
        zones = {
            0: [(r, c)
                for r in range(1, hc)
                for c in range(1, hc)
                if (r, c) not in occupied
                   and self._grid[r, c] == CELL_DIRT],
            1: [(r, c)
                for r in range(hc + 1, N - 1)
                for c in range(hc + 1, N - 1)
                if (r, c) not in occupied
                   and self._grid[r, c] == CELL_DIRT],
        }

        for agent_id in [0, 1]:
            available = list(zones[agent_id])
            if len(available) < self.n_balls:
                # Ampliar la zona si no hay suficientes celdas
                available = [
                    (r, c)
                    for r in range(1, N - 1)
                    for c in range(1, N - 1)
                    if (r, c) not in occupied
                       and self._grid[r, c] == CELL_DIRT
                ]
            indices = rng.choice(len(available),
                                 size=self.n_balls,
                                 replace=False)
            for idx in indices:
                r, c = available[idx]
                self._balls[agent_id].append([r, c])
                occupied.add((r, c))

    # ── Render ────────────────────────────────────────────────────────────

    def render(self):
        """
        Renderiza el estado actual. Se delega a renderer.py (Entrega 2).
        Este método devuelve la info necesaria para el renderer.
        """
        if self.render_mode == "human":
            if self._renderer is None:
                # Import diferido para no requerir pygame en modo headless
                from renderer import MarbleRenderer
                self._renderer = MarbleRenderer(self)
            self._renderer.draw(self._last_event)
        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                from renderer import MarbleRenderer
                self._renderer = MarbleRenderer(self, headless=True)
            return self._renderer.get_rgb_array()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ── Representación legible ─────────────────────────────────────────────

    def __repr__(self) -> str:
        alive = {k: sum(1 for b in v if b is not None)
                 for k, v in self._balls.items()}
        return (f"MarbleEnv(level={self.level}, N={self.N}, "
                f"step={self._step_count}, "
                f"turn=A{self._current_agent + 1}, "
                f"alive={alive}, "
                f"captured={dict(self._captured)})")

    def render_ascii(self) -> str:
        """Debug: imprime el tablero en ASCII en la terminal."""
        N     = self.N
        lines = []
        ball_map = {}
        for agent_id in [0, 1]:
            for i, ball in enumerate(self._balls[agent_id]):
                if ball is not None:
                    ball_map[(ball[0], ball[1])] = ("1" if agent_id == 0 else "2")
        marble_map = {
            tuple(self._marble_pos[0]): "M",
            tuple(self._marble_pos[1]): "m",
        }
        for r in range(N):
            row = []
            for c in range(N):
                cell = self._grid[r, c]
                pos  = (r, c)
                if pos in marble_map:
                    row.append(marble_map[pos])
                elif pos in ball_map:
                    row.append(ball_map[pos])
                elif cell == CELL_EDGE:
                    row.append("#")
                elif cell == CELL_HOLE:
                    row.append("O")
                elif cell == CELL_ROCK:
                    row.append("R")
                else:
                    row.append(".")
            lines.append(" ".join(row))
        return "\n".join(lines)


# ─────────────────────────────────────────────
#  Test básico sin renderer
# ─────────────────────────────────────────────

def _test_env():
    """Verifica que el entorno funciona correctamente sin pygame."""
    print("=" * 50)
    print("Test MarbleEnv — sin renderizado")
    print("=" * 50)

    for level in [1, 2, 3]:
        cfg = LEVEL_CONFIG[level]
        print(f"\nNivel {level}: {cfg['description']}")
        env = MarbleEnv(level=level, render_mode=None, seed=42)
        obs, info = env.reset(seed=42)

        print(f"  Grid: {env.N}×{env.N}")
        print(f"  Obs shape: {obs.shape}")
        print(f"  Action space: {env.action_space.n}")
        print(f"  Bolitas A1 vivas: {info['balls_alive'][0]}")
        print(f"  Bolitas A2 vivas: {info['balls_alive'][1]}")

        # 10 pasos aleatorios
        total_reward = [0.0, 0.0]
        for step in range(20):
            agent = env.current_agent
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward[agent] += reward
            if terminated or truncated:
                print(f"  Terminó en paso {step + 1}")
                break

        print(f"  Recompensa acumulada — A1: {total_reward[0]:.1f}, A2: {total_reward[1]:.1f}")
        print(f"  Capturas: {info['captured']}")
        print(env.render_ascii())
        env.close()

    print("\n✓ Todos los niveles pasan el test básico.")


if __name__ == "__main__":
    _test_env()
