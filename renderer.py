"""
renderer.py  —  Canicas Bolivianas RL
Renderizador pygame con pixel art, HUD de entrenamiento y animaciones.

Modos:
  render_mode="human"     → ventana pygame a 60 FPS
  render_mode="rgb_array" → array numpy, sin ventana (para grabación)
  render_mode=None        → headless, sin imports de display

Responsabilidades:
  - Dibujar el tablero de tierra (tiles procedurales de assets.py)
  - Dibujar canicas disparadoras y bolitas con efecto vidrio (assets.py)
  - Animación de trayectoria (línea punteada que aparece frame a frame)
  - Animación de captura (flash + partículas que se expanden)
  - Animación de rebote en borde/roca (pequeño shake)
  - HUD lateral: episodio, recompensa, ε, método, marcador, mini-gráfica
  - Leyenda de colores y nivel activo
"""

import os
import pygame
import math
import numpy as np
from typing import Optional, List, Dict, Any, Tuple

from assets import SpriteSheet, PALETTE
from config import CFG


# ─────────────────────────────────────────────
#  Constantes visuales
# ─────────────────────────────────────────────

CELL     = CFG["cell_size"]       # 56 px por celda
HUD_W    = CFG["hud_width"]       # 220 px panel lateral
TRAJ_COL = (255, 240, 180, 180)   # color línea de trayectoria (RGBA)
GRID_COL = (80, 60, 35, 40)       # líneas de cuadrícula (RGBA)


# ─────────────────────────────────────────────
#  Clase partícula de animación
# ─────────────────────────────────────────────

class Particle:
    """Partícula de la animación de captura."""
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life",
                 "color", "size", "surf")

    def __init__(self, x: float, y: float,
                 vx: float, vy: float,
                 color: tuple, size: int = 6, life: int = 25):
        self.x       = x
        self.y       = y
        self.vx      = vx
        self.vy      = vy
        self.life    = life
        self.max_life = life
        self.color   = color
        self.size    = size
        self.surf    = None   # se crea en primer draw

    def update(self):
        self.x    += self.vx
        self.y    += self.vy
        self.vy   += 0.18    # gravedad leve
        self.vx   *= 0.92    # fricción
        self.life -= 1

    def draw(self, surface: pygame.Surface):
        if self.life <= 0:
            return
        alpha = int(220 * (self.life / self.max_life))
        r = max(1, int(self.size * (self.life / self.max_life)))
        s = pygame.Surface((r * 2, r * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (*self.color[:3], alpha), (r, r), r)
        surface.blit(s, (int(self.x) - r, int(self.y) - r))

    @property
    def alive(self) -> bool:
        return self.life > 0


# ─────────────────────────────────────────────
#  Mini gráfica de recompensas en el HUD
# ─────────────────────────────────────────────

class RewardMiniChart:
    """Barras de historial de recompensas en el panel HUD."""

    def __init__(self, max_values: int = 30):
        self.history_a1: List[float] = []
        self.history_a2: List[float] = []
        self.max_values = max_values

    def push(self, reward: float, agent_id: int):
        lst = self.history_a1 if agent_id == 0 else self.history_a2
        lst.append(reward)
        if len(lst) > self.max_values:
            lst.pop(0)

    def draw(self, surface: pygame.Surface,
             x: int, y: int, w: int, h: int):
        """Dibuja la mini-gráfica en el rectángulo (x,y,w,h)."""
        # Fondo
        bg = pygame.Surface((w, h), pygame.SRCALPHA)
        bg.fill((30, 22, 14, 160))
        surface.blit(bg, (x, y))
        pygame.draw.rect(surface, (80, 60, 35), (x, y, w, h), 1)

        # Línea cero
        zero_y = y + h // 2
        pygame.draw.line(surface, (70, 55, 38), (x, zero_y), (x + w, zero_y), 1)

        # Escala
        all_vals = self.history_a1 + self.history_a2
        if not all_vals:
            return
        max_v = max(abs(v) for v in all_vals) or 1.0

        def _draw_bars(history, color, offset_x):
            if not history:
                return
            bar_w = max(1, (w // 2 - 4) // max(len(history), 1))
            for i, v in enumerate(history):
                bx   = x + offset_x + i * bar_w
                norm = v / max_v
                bh   = int(abs(norm) * (h // 2 - 4))
                if norm >= 0:
                    rect = pygame.Rect(bx, zero_y - bh, max(1, bar_w - 1), bh)
                else:
                    rect = pygame.Rect(bx, zero_y, max(1, bar_w - 1), bh)
                pygame.draw.rect(surface, color, rect)

        _draw_bars(self.history_a1, CFG["hud_accent_a1"], 2)
        _draw_bars(self.history_a2, CFG["hud_accent_a2"], w // 2 + 2)


# ─────────────────────────────────────────────
#  Clase principal del renderer
# ─────────────────────────────────────────────

class MarbleRenderer:
    """
    Renderizador completo para MarbleEnv.

    Se instancia desde MarbleEnv.render() o directamente:
        renderer = MarbleRenderer(env)
        renderer.draw(event_info)

    Parámetros:
        env         : instancia de MarbleEnv
        headless    : True para rgb_array sin ventana visible
    """

    def __init__(self, env, headless: bool = False):
        self.env      = env
        self.headless = headless
        self.N        = env.N

        # Tamaño del tablero en píxeles
        self.board_w  = self.N * CELL
        self.board_h  = self.N * CELL
        self.win_w    = self.board_w + HUD_W
        self.win_h    = self.board_h

        # Estado de animación
        self._particles:    List[Particle] = []
        self._traj_points:  List[Tuple[int,int]] = []
        self._traj_frame:   int  = 0
        self._flash_timer:  int  = 0
        self._flash_color:  tuple = (255, 255, 255)
        self._shake_timer:  int  = 0
        self._shake_offset: Tuple[int,int] = (0, 0)

        # Estado del HUD
        self._episode:      int   = 0
        self._total_reward: List[float] = [0.0, 0.0]
        self._epsilon:      float = 1.0
        self._method_name:  str   = "—"
        self._mini_chart    = RewardMiniChart(max_values=30)
        self._step_history: List[Dict] = []   # historial para training log

        # Inicializar pygame
        if not pygame.get_init():
            pygame.init()

        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            self.screen = pygame.Surface((self.win_w, self.win_h))
        else:
            self.screen = pygame.display.set_mode((self.win_w, self.win_h))
            pygame.display.set_caption(CFG["window_title"])

        self.clock  = pygame.time.Clock()
        self.font_m = pygame.font.SysFont("monospace", 13)
        self.font_s = pygame.font.SysFont("monospace", 11)
        self.font_l = pygame.font.SysFont("monospace", 16, bold=True)

        # Cargar sprites
        self.sprites = SpriteSheet(self.board_w, self.board_h)

        # Surface del tablero (se actualiza cada frame)
        self._board_surf = pygame.Surface((self.board_w, self.board_h))

        # Surface del HUD
        self._hud_surf   = pygame.Surface((HUD_W, self.win_h))

        # Overlay para líneas de cuadrícula (creado una sola vez)
        self._grid_overlay = self._build_grid_overlay()

    # ── Métodos públicos ───────────────────────────────────────────────────

    def set_training_state(self,
                           episode:      int   = 0,
                           epsilon:      float = 1.0,
                           method_name:  str   = "—",
                           reward_a1:    float = 0.0,
                           reward_a2:    float = 0.0):
        """
        Actualiza los datos que muestra el HUD.
        Llamar desde train.py al inicio de cada episodio/step.
        """
        self._episode       = episode
        self._epsilon       = epsilon
        self._method_name   = method_name
        self._total_reward  = [reward_a1, reward_a2]

    def push_reward(self, reward: float, agent_id: int):
        """Registra una recompensa en la mini-gráfica del HUD."""
        self._mini_chart.push(reward, agent_id)
        self._total_reward[agent_id] += reward

    def draw(self, event: Optional[Dict] = None):
        """
        Frame principal. Dibuja tablero + HUD + animaciones.
        Llamar una vez por step del entorno.
        """
        if event is None:
            event = {}

        # Procesar evento para animaciones
        self._process_event(event)

        # Actualizar partículas
        self._particles = [p for p in self._particles if p.alive]
        for p in self._particles:
            p.update()

        # Shake offset (rebote)
        if self._shake_timer > 0:
            amp = self._shake_timer
            self._shake_offset = (
                np.random.randint(-amp, amp + 1),
                np.random.randint(-amp, amp + 1),
            )
            self._shake_timer -= 1
        else:
            self._shake_offset = (0, 0)

        # ── Dibujar tablero
        self._draw_board()

        # ── Dibujar HUD
        self._draw_hud()

        # ── Componer pantalla final
        ox, oy = self._shake_offset
        self.screen.blit(self._board_surf, (ox, oy))
        self.screen.blit(self._hud_surf,   (self.board_w, 0))

        # Flash de captura (overlay blanco/verde sobre todo)
        if self._flash_timer > 0:
            alpha = int(160 * (self._flash_timer / 8))
            alpha = max(0, min(255, alpha))
            flash = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
            flash.fill((*self._flash_color[:3], alpha))
            self.screen.blit(flash, (0, 0))
            self._flash_timer -= 1

        if not self.headless:
            pygame.display.flip()
            self.clock.tick(CFG["fps_human"])

        # Procesar eventos de cierre de ventana
        if not self.headless:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self.close()
                    return False
        return True

    def get_rgb_array(self) -> np.ndarray:
        """Retorna el frame actual como array numpy (H, W, 3) uint8."""
        self.draw()
        return pygame.surfarray.array3d(self.screen).transpose(1, 0, 2)

    def close(self):
        if not self.headless and pygame.get_init():
            pygame.quit()

    # ── Dibujo del tablero ─────────────────────────────────────────────────

    def _draw_board(self):
        surf = self._board_surf

        # 1. Fondo de tierra
        surf.blit(self.sprites.dirt_bg, (0, 0))

        # 2. Overlay oscuro en borde (efecto vignette leve)
        self._draw_vignette(surf)

        # 3. Cuadrícula
        surf.blit(self._grid_overlay, (0, 0))

        # 4. Hoyo central
        hc   = self.N // 2
        hx   = hc * CELL + CELL // 2
        hy   = hc * CELL + CELL // 2
        hole = self.sprites.hole
        surf.blit(hole,
                  (hx - hole.get_width() // 2,
                   hy - hole.get_height() // 2))

        # Anillo de atracción (círculo punteado alrededor del hoyo)
        self._draw_hole_ring(surf, hx, hy)

        # 5. Rocas (nivel 2 y 3)
        for rr, cc in self.env._rocks_pos:
            rx = cc * CELL + CELL // 2
            ry = rr * CELL + CELL // 2
            rock = self.sprites.rock
            surf.blit(rock,
                      (rx - rock.get_width() // 2,
                       ry - rock.get_height() // 2))

        # 6. Trayectoria animada
        self._draw_trajectory(surf)

        # 7. Bolitas de cada equipo
        self._draw_balls(surf)

        # 8. Canicas disparadoras (encima de las bolitas)
        self._draw_marbles(surf)

        # 9. Partículas
        for p in self._particles:
            p.draw(surf)

        # 10. Indicador de turno activo (texto en tablero)
        self._draw_turn_indicator(surf)

    def _draw_vignette(self, surf: pygame.Surface):
        """Borde oscuro para dar profundidad al tablero."""
        v = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        thickness = CELL
        for i in range(thickness):
            alpha = int(90 * (1 - i / thickness))
            col   = (0, 0, 0, alpha)
            # Borde superior e inferior
            pygame.draw.rect(v, col,
                             pygame.Rect(i, i, self.board_w - 2*i, 1))
            pygame.draw.rect(v, col,
                             pygame.Rect(i, self.board_h - i - 1,
                                        self.board_w - 2*i, 1))
            # Borde izquierdo y derecho
            pygame.draw.rect(v, col,
                             pygame.Rect(i, i, 1, self.board_h - 2*i))
            pygame.draw.rect(v, col,
                             pygame.Rect(self.board_w - i - 1, i,
                                        1, self.board_h - 2*i))
        surf.blit(v, (0, 0))

    def _build_grid_overlay(self) -> pygame.Surface:
        """Crea la superficie de cuadrícula una sola vez."""
        overlay = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        for i in range(self.N + 1):
            x = i * CELL
            y = i * CELL
            pygame.draw.line(overlay, GRID_COL,
                             (x, 0), (x, self.board_h), 1)
            pygame.draw.line(overlay, GRID_COL,
                             (0, y), (self.board_w, y), 1)
        return overlay

    def _draw_hole_ring(self, surf: pygame.Surface, hx: int, hy: int):
        """Anillo punteado alrededor del hoyo (radio de atracción visual)."""
        ring = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        radius = int(CELL * 0.85)
        n_dots = 20
        for i in range(n_dots):
            angle = 2 * math.pi * i / n_dots
            dx    = int(radius * math.cos(angle))
            dy    = int(radius * math.sin(angle))
            pygame.draw.circle(ring, (29, 158, 117, 100),
                               (hx + dx, hy + dy), 2)
        surf.blit(ring, (0, 0))

    def _draw_trajectory(self, surf: pygame.Surface):
        """
        Dibuja la trayectoria de la canica como línea punteada animada.
        Aparece punto a punto (frame a frame) para sensación de movimiento.
        """
        if not self._traj_points:
            return

        visible = self._traj_points[:self._traj_frame + 1]
        if len(visible) < 2:
            return

        traj_surf = pygame.Surface((self.board_w, self.board_h), pygame.SRCALPHA)
        for i in range(1, len(visible)):
            # Fading: puntos más lejanos más transparentes
            alpha = max(40, 180 - (len(visible) - i) * 15)
            col   = (*TRAJ_COL[:3], alpha)
            pygame.draw.line(traj_surf, col,
                             visible[i - 1], visible[i], 2)
            # Puntos en cada vértice
            pygame.draw.circle(traj_surf, col, visible[i], 3)

        surf.blit(traj_surf, (0, 0))

        # Avanzar la animación
        if self._traj_frame < len(self._traj_points) - 1:
            self._traj_frame += 2   # velocidad de la animación de trayectoria

    def _draw_balls(self, surf: pygame.Surface):
        """Dibuja todas las bolitas vivas de ambos equipos."""
        for agent_id in [0, 1]:
            balls   = self.env.ball_positions[agent_id]
            sprites = (self.sprites.ball_A1
                       if agent_id == 0
                       else self.sprites.ball_A2)
            for i, ball in enumerate(balls):
                if ball is None:
                    continue
                r, c   = ball
                px     = c * CELL + CELL // 2
                py     = r * CELL + CELL // 2
                sprite = sprites[i % len(sprites)]
                sw, sh = sprite.get_size()

                # Sombra
                shadow = pygame.Surface((sw, sh // 3), pygame.SRCALPHA)
                pygame.draw.ellipse(shadow,
                                    (0, 0, 0, 60),
                                    (0, 0, sw, sh // 3))
                surf.blit(shadow,
                          (px - sw // 2, py + sh // 2 - 2))

                # Bolita
                surf.blit(sprite, (px - sw // 2, py - sh // 2))

                # Número de índice (debug visual, pequeño)
                idx_label = self.font_s.render(str(i + 1), True,
                                               (255, 255, 255, 180))
                surf.blit(idx_label,
                          (px - 3, py - 5))

    def _draw_marbles(self, surf: pygame.Surface):
        """Dibuja las canicas disparadoras de ambos agentes."""
        for agent_id in [0, 1]:
            r, c   = self.env.marble_positions[agent_id]
            px     = c * CELL + CELL // 2
            py     = r * CELL + CELL // 2
            sprite = (self.sprites.marble_A1
                      if agent_id == 0
                      else self.sprites.marble_A2)
            sw, sh = sprite.get_size()

            # Sombra más grande (canica disparadora es mayor)
            shadow = pygame.Surface((sw, sh // 3 + 4), pygame.SRCALPHA)
            pygame.draw.ellipse(shadow,
                                (0, 0, 0, 80),
                                (0, 0, sw, sh // 3 + 4))
            surf.blit(shadow, (px - sw // 2, py + sh // 2 - 2))

            # Canica
            surf.blit(sprite, (px - sw // 2, py - sh // 2))

            # Indicador de agente activo: anillo pulsante
            if agent_id == self.env.current_agent:
                pulse = int(255 * abs(math.sin(pygame.time.get_ticks() / 300)))
                col   = (CFG["hud_accent_a1"] if agent_id == 0
                         else CFG["hud_accent_a2"])
                ring_surf = pygame.Surface((sw + 12, sh + 12), pygame.SRCALPHA)
                pygame.draw.circle(ring_surf,
                                   (*col, pulse),
                                   ((sw + 12) // 2, (sh + 12) // 2),
                                   (sw + 12) // 2, 2)
                surf.blit(ring_surf,
                          (px - (sw + 12) // 2, py - (sh + 12) // 2))

    def _draw_turn_indicator(self, surf: pygame.Surface):
        """Texto pequeño en esquina inferior izquierda del tablero."""
        agent = self.env.current_agent
        label = f"Turno: Agente {'1' if agent == 0 else '2'}"
        col   = (CFG["hud_accent_a1"] if agent == 0
                 else CFG["hud_accent_a2"])
        text  = self.font_s.render(label, True, col)
        bg    = pygame.Surface((text.get_width() + 10,
                                text.get_height() + 6), pygame.SRCALPHA)
        bg.fill((15, 10, 5, 160))
        surf.blit(bg,   (6, self.board_h - text.get_height() - 12))
        surf.blit(text, (11, self.board_h - text.get_height() - 9))

    # ── HUD lateral ────────────────────────────────────────────────────────

    def _draw_hud(self):
        surf = self._hud_surf
        surf.fill(CFG["hud_bg"])

        # Línea separadora izquierda
        pygame.draw.line(surf,
                         (70, 55, 38),
                         (0, 0), (0, self.win_h), 1)

        y    = 14
        pad  = 12

        # ── Título
        y = self._hud_title(surf, y, pad)

        # ── Nivel y método
        y = self._hud_section(surf, y, pad,
                               f"Nivel",
                               str(self.env.level),
                               CFG["hud_text"])
        y = self._hud_section(surf, y, pad,
                               "Método",
                               self._method_name,
                               CFG["hud_text"])

        y += 4
        pygame.draw.line(surf, (55, 42, 28),
                         (pad, y), (HUD_W - pad, y), 1)
        y += 8

        # ── Episodio y paso
        y = self._hud_section(surf, y, pad,
                               "Episodio",
                               str(self._episode),
                               CFG["hud_text"])
        y = self._hud_section(surf, y, pad,
                               "Paso",
                               str(self.env._step_count),
                               CFG["hud_text"])

        y += 4
        pygame.draw.line(surf, (55, 42, 28),
                         (pad, y), (HUD_W - pad, y), 1)
        y += 8

        # ── Epsilon con barra
        y = self._hud_epsilon(surf, y, pad)

        y += 4
        pygame.draw.line(surf, (55, 42, 28),
                         (pad, y), (HUD_W - pad, y), 1)
        y += 8

        # ── Recompensas acumuladas
        y = self._hud_rewards(surf, y, pad)

        y += 4
        pygame.draw.line(surf, (55, 42, 28),
                         (pad, y), (HUD_W - pad, y), 1)
        y += 8

        # ── Marcador (bolitas capturadas)
        y = self._hud_score(surf, y, pad)

        y += 4
        pygame.draw.line(surf, (55, 42, 28),
                         (pad, y), (HUD_W - pad, y), 1)
        y += 8

        # ── Mini gráfica de recompensas
        y = self._hud_minigraph(surf, y, pad)

        y += 4
        pygame.draw.line(surf, (55, 42, 28),
                         (pad, y), (HUD_W - pad, y), 1)
        y += 8

        # ── Leyenda de colores
        self._hud_legend(surf, y, pad)

    def _hud_title(self, surf, y, pad) -> int:
        title = self.font_l.render("Canicas RL", True, (235, 215, 170))
        surf.blit(title, (pad, y))
        y += title.get_height() + 2
        sub = self.font_s.render("Bolivia — Multiagente", True, CFG["hud_dim"])
        surf.blit(sub, (pad, y))
        return y + sub.get_height() + 10

    def _hud_section(self, surf, y, pad,
                     label: str, value: str,
                     value_color: tuple) -> int:
        lbl = self.font_s.render(label, True, CFG["hud_dim"])
        val = self.font_m.render(value, True, value_color)
        surf.blit(lbl, (pad, y))
        surf.blit(val, (HUD_W - val.get_width() - pad, y))
        return y + max(lbl.get_height(), val.get_height()) + 4

    def _hud_epsilon(self, surf, y, pad) -> int:
        eps    = self._epsilon
        lbl    = self.font_s.render("Epsilon (ε)", True, CFG["hud_dim"])
        val    = self.font_m.render(f"{eps:.3f}", True,
                                    self._eps_color(eps))
        surf.blit(lbl, (pad, y))
        surf.blit(val, (HUD_W - val.get_width() - pad, y))
        y += lbl.get_height() + 4

        # Barra de epsilon
        bar_w = HUD_W - pad * 2
        bar_h = 6
        pygame.draw.rect(surf, (45, 35, 22),
                         (pad, y, bar_w, bar_h), border_radius=3)
        filled = int(bar_w * eps)
        if filled > 0:
            pygame.draw.rect(surf, self._eps_color(eps),
                             (pad, y, filled, bar_h), border_radius=3)
        return y + bar_h + 8

    def _eps_color(self, eps: float) -> tuple:
        """Verde cuando explora poco (eps bajo), naranja cuando explora mucho."""
        if eps > 0.6:
            return (216, 120, 74)
        elif eps > 0.25:
            return (216, 176, 74)
        else:
            return (90, 200, 120)

    def _hud_rewards(self, surf, y, pad) -> int:
        lbl = self.font_s.render("Recompensa acum.", True, CFG["hud_dim"])
        surf.blit(lbl, (pad, y))
        y += lbl.get_height() + 3

        for agent_id, col in [(0, CFG["hud_accent_a1"]),
                               (1, CFG["hud_accent_a2"])]:
            tag  = self.font_s.render(f"  A{agent_id + 1}", True, col)
            r    = self._total_reward[agent_id]
            val  = self.font_m.render(f"{r:+.1f}", True,
                                      (100, 210, 120) if r >= 0
                                      else (210, 90, 90))
            surf.blit(tag, (pad, y))
            surf.blit(val, (HUD_W - val.get_width() - pad, y))
            y   += tag.get_height() + 3

        return y + 2

    def _hud_score(self, surf, y, pad) -> int:
        lbl = self.font_s.render("Capturas", True, CFG["hud_dim"])
        surf.blit(lbl, (pad, y))
        y += lbl.get_height() + 3

        n_balls = self.env.n_balls
        for agent_id, col in [(0, CFG["hud_accent_a1"]),
                               (1, CFG["hud_accent_a2"])]:
            cap   = self.env.captured_count[agent_id]
            alive = sum(1 for b in self.env.ball_positions[agent_id]
                        if b is not None)
            tag   = self.font_s.render(f"  A{agent_id + 1}", True, col)
            val   = self.font_m.render(
                f"{cap}/{n_balls}  vivas:{alive}",
                True, CFG["hud_text"]
            )
            surf.blit(tag, (pad, y))
            surf.blit(val, (HUD_W - val.get_width() - pad, y))
            y += tag.get_height() + 3

            # Bolitas como iconos pequeños
            dot_x = pad + 18
            for i in range(n_balls):
                col_dot = col if i < cap else (50, 40, 28)
                pygame.draw.circle(surf, col_dot,
                                   (dot_x + i * 14, y), 5)
                if i < cap:
                    pygame.draw.circle(surf, (255, 255, 255, 100),
                                       (dot_x + i * 14 - 1, y - 1), 2)
            y += 14

        return y + 2

    def _hud_minigraph(self, surf, y, pad) -> int:
        lbl = self.font_s.render("Historial recompensas", True, CFG["hud_dim"])
        surf.blit(lbl, (pad, y))
        y  += lbl.get_height() + 4

        chart_h = 52
        self._mini_chart.draw(surf, pad, y, HUD_W - pad * 2, chart_h)

        # Etiquetas A1 / A2
        a1_lbl = self.font_s.render("A1", True, CFG["hud_accent_a1"])
        a2_lbl = self.font_s.render("A2", True, CFG["hud_accent_a2"])
        surf.blit(a1_lbl, (pad + 2,        y + chart_h + 2))
        surf.blit(a2_lbl, (pad + HUD_W//2, y + chart_h + 2))

        return y + chart_h + a1_lbl.get_height() + 6

    def _hud_legend(self, surf, y, pad):
        lbl = self.font_s.render("Leyenda", True, CFG["hud_dim"])
        surf.blit(lbl, (pad, y))
        y  += lbl.get_height() + 4

        items = [
            (CFG["hud_accent_a1"], "Agente 1 (azul)"),
            (CFG["hud_accent_a2"], "Agente 2 (terracota)"),
            (PALETTE["hole_ring"],  "Hoyo central"),
            (PALETTE["rock"],       "Roca/obstáculo"),
        ]
        for col, text in items:
            pygame.draw.circle(surf, col, (pad + 6, y + 6), 5)
            t = self.font_s.render(text, True, CFG["hud_dim"])
            surf.blit(t, (pad + 16, y))
            y += t.get_height() + 4

    # ── Animaciones ────────────────────────────────────────────────────────

    def _process_event(self, event: Dict):
        """Traduce un evento del entorno a animaciones visuales."""
        etype  = event.get("type", "")
        agent  = event.get("agent", 0)
        traj   = event.get("trajectory", [])
        reward = event.get("reward", 0.0)

        # Actualizar mini-gráfica
        if reward != 0.0:
            self._mini_chart.push(reward, agent)

        # Construir puntos de trayectoria en píxeles
        if traj and len(traj) > 1:
            self._traj_points = [
                (c * CELL + CELL // 2, r * CELL + CELL // 2)
                for r, c in traj
            ]
            self._traj_frame = 0
        elif etype == "reset":
            self._traj_points = []

        # Flash + partículas según tipo de evento
        if etype == "capture_rival_ball":
            self._flash_timer = 8
            self._flash_color = (100, 230, 160)
            self._spawn_capture_particles(traj, agent)

        elif etype == "own_ball_in_hole":
            self._flash_timer = 6
            self._flash_color = (220, 80, 60)

        elif etype == "expel_rival_ball":
            self._flash_timer = 5
            self._flash_color = (220, 190, 80)

        elif etype in ("collision_no_capture",):
            if traj:
                last = traj[-1]
                self._spawn_collision_particles(last, agent)

        elif etype in ("win", "lose"):
            self._flash_timer = 15
            self._flash_color = ((80, 230, 120) if etype == "win"
                                 else (230, 60, 60))
            self._shake_timer = 6

        elif etype == "reset":
            self._particles   = []
            self._flash_timer = 0
            self._shake_timer = 0

    def _spawn_capture_particles(self, traj: List, agent_id: int):
        """Partículas de captura: explotan desde el hoyo central."""
        hc   = self.env.N // 2
        hpx  = hc * CELL + CELL // 2
        hpy  = hc * CELL + CELL // 2
        col  = (PALETTE["A1_swirl1"] if agent_id == 0
                else PALETTE["A2_swirl1"])

        for i in range(18):
            angle = 2 * math.pi * i / 18 + np.random.uniform(-0.2, 0.2)
            speed = np.random.uniform(2.0, 5.5)
            vx    = math.cos(angle) * speed
            vy    = math.sin(angle) * speed - 1.5
            size  = np.random.randint(4, 9)
            life  = np.random.randint(18, 32)
            self._particles.append(
                Particle(hpx, hpy, vx, vy, col, size, life)
            )

    def _spawn_collision_particles(self, pos: List, agent_id: int):
        """Partículas pequeñas en el punto de colisión."""
        r, c  = pos
        px    = c * CELL + CELL // 2
        py    = r * CELL + CELL // 2
        col   = (PALETTE["A1_swirl2"] if agent_id == 0
                 else PALETTE["A2_swirl2"])

        for i in range(6):
            angle = np.random.uniform(0, 2 * math.pi)
            speed = np.random.uniform(0.8, 2.5)
            self._particles.append(
                Particle(px, py,
                         math.cos(angle) * speed,
                         math.sin(angle) * speed - 0.5,
                         col, size=4, life=14)
            )


# ─────────────────────────────────────────────
#  Test visual standalone
# ─────────────────────────────────────────────

def _preview_renderer():
    """
    Ejecuta el renderer con acciones aleatorias para verificar visualmente.
    python renderer.py [nivel]
    """
    import sys
    import os
    from marble_env import MarbleEnv

    level = int(sys.argv[1]) if len(sys.argv) > 1 else 1

    env      = MarbleEnv(level=level, render_mode="human", seed=42)
    obs, _   = env.reset(seed=42)
    renderer = MarbleRenderer(env)
    renderer.set_training_state(episode=1, epsilon=0.85,
                                method_name="random", reward_a1=0, reward_a2=0)

    running  = True
    step     = 0
    ep       = 1

    while running:
        # Eventos teclado
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                if event.key == pygame.K_r:
                    obs, _ = env.reset()
                    ep    += 1
                    renderer.set_training_state(
                        episode=ep, epsilon=max(0.05, 0.95 ** ep),
                        method_name="random",
                        reward_a1=0, reward_a2=0,
                    )

        action   = env.action_space.sample()
        agent    = env.current_agent
        obs, reward, terminated, truncated, info = env.step(action)
        renderer.push_reward(reward, agent)

        ok = renderer.draw(info["last_event"])
        if not ok:
            break

        step += 1
        if terminated or truncated:
            obs, _ = env.reset()
            ep    += 1
            step   = 0
            renderer.set_training_state(
                episode=ep, epsilon=max(0.05, 0.97 ** ep),
                method_name="DQN (demo)",
                reward_a1=renderer._total_reward[0],
                reward_a2=renderer._total_reward[1],
            )
            renderer._total_reward = [0.0, 0.0]

    env.close()
    renderer.close()
    print("Demo cerrado.")


if __name__ == "__main__":
    import os
    _preview_renderer()
