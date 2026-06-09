"""
assets.py  —  Canicas Bolivianas RL
Genera todos los sprites del juego en memoria con pygame.
Sin imágenes externas: todo dibujado con pygame.draw y Surface.

Tipos de sprite:
  - Canica disparadora  (grande, 40px)  ×2 equipos
  - Bolita de juego     (mediana, 28px) ×2 equipos
  - Hoyo central        (30px)
  - Roca / obstáculo    (32px)
  - Tablero de tierra   (superficie tileable)
  - Partícula           (6px, para animaciones)
"""

import pygame
import math
import random

# ─────────────────────────────────────────────
#  Paleta de colores por equipo / elemento
# ─────────────────────────────────────────────
PALETTE = {
    # Agente 1: azul-celeste (como en la referencia)
    "A1_base":    (90,  172, 207),
    "A1_swirl1":  (184, 232, 240),
    "A1_swirl2":  (240, 192, 144),
    "A1_rim":     (30,  106, 138),

    # Agente 2: terracota-salmón
    "A2_base":    (216, 120,  74),
    "A2_swirl1":  (126, 207, 223),
    "A2_swirl2":  (248, 208, 160),
    "A2_rim":     (138,  48,  24),

    # Bolitas del equipo 1 (verde-menta)
    "B1_base":    (112, 184, 120),
    "B1_swirl1":  (168, 200, 248),
    "B1_swirl2":  (248, 224, 160),
    "B1_rim":     ( 42, 104,  56),

    # Bolitas del equipo 2 (rojo-rosa)
    "B2_base":    (224, 128, 128),
    "B2_swirl1":  (140, 212, 232),
    "B2_swirl2":  (248, 168, 168),
    "B2_rim":     (144,  40,  40),

    # Misceláneos
    "hole_dark":  ( 20,  18,  16),
    "hole_ring":  ( 29, 158, 117),
    "rock":       (110, 100,  85),
    "rock_dark":  ( 72,  64,  52),
    "shine":      (255, 255, 255),
    "dirt_base":  (168, 130,  80),
    "dirt_dark":  (140, 100,  56),
    "dirt_light": (192, 158, 110),
    "border":     ( 95,  70,  35),
}


# ─────────────────────────────────────────────
#  Helpers internos
# ─────────────────────────────────────────────

def _new_surface(size: int) -> pygame.Surface:
    """Surface cuadrada con canal alpha (SRCALPHA)."""
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    surf.fill((0, 0, 0, 0))
    return surf


def _draw_swirl_path(surf: pygame.Surface,
                     cx: float, cy: float, r: float,
                     color: tuple, alpha: int,
                     t_start: float, t_end: float,
                     width_factor: float = 0.35,
                     n_points: int = 60) -> None:
    """
    Dibuja un remolino curvo dentro de la canica usando una curva paramétrica
    que imita la forma de los swirls de la imagen de referencia.

    La curva es una espiral tipo 'S' generada con seno/coseno desfasados.
    Se rasteriza como polígono relleno con transparencia.
    """
    clip = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    clip.fill((0, 0, 0, 0))

    # Genera puntos del lado "ida" y "vuelta" para formar un polígono cerrado
    half_w = r * width_factor
    points_fwd = []
    points_bwd = []

    for i in range(n_points + 1):
        t = t_start + (t_end - t_start) * (i / n_points)
        # Curva principal: espiral ovalada
        px = cx + r * 0.72 * math.cos(t) * math.sin(t * 0.5 + 0.3)
        py = cy + r * 0.88 * math.sin(t) + r * 0.18 * math.cos(t * 1.6)
        # Normal perpendicular a la tangente
        dt = 0.01
        tx2 = cx + r * 0.72 * math.cos(t + dt) * math.sin((t + dt) * 0.5 + 0.3)
        ty2 = cy + r * 0.88 * math.sin(t + dt) + r * 0.18 * math.cos((t + dt) * 1.6)
        dx, dy = tx2 - px, ty2 - py
        length = math.hypot(dx, dy) or 1
        nx, ny = -dy / length, dx / length
        # Ancho que varía a lo largo del swirl (más grueso en el centro)
        w = half_w * math.sin(math.pi * (i / n_points)) + half_w * 0.3
        points_fwd.append((px + nx * w, py + ny * w))
        points_bwd.append((px - nx * w, py - ny * w))

    polygon = points_fwd + list(reversed(points_bwd))
    if len(polygon) >= 3:
        col_with_alpha = (*color[:3], alpha)
        pygame.draw.polygon(clip, col_with_alpha, polygon)

    # Clip circular para que el swirl no salga de la canica
    mask = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    mask.fill((0, 0, 0, 0))
    pygame.draw.circle(mask, (255, 255, 255, 255),
                       (int(cx), int(cy)), int(r - 1))
    clip.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    surf.blit(clip, (0, 0))


def _draw_marble_base(surf: pygame.Surface,
                      cx: int, cy: int, r: int,
                      base_color: tuple, rim_color: tuple,
                      transparency: int = 200) -> None:
    """Esfera base con gradiente radial simulado (círculos concéntricos)."""
    steps = max(r, 1)
    for i in range(steps, 0, -1):
        t = i / steps                          # 1.0 = borde, 0.0 = centro
        # Mezcla base_color (centro) → base_color oscurecido (borde)
        factor_r = 1.0 - t * 0.45
        factor_g = 1.0 - t * 0.40
        factor_b = 1.0 - t * 0.30
        # Desplaza el gradiente hacia arriba-izquierda para sensación 3D
        offset_x = int(-r * 0.12 * t)
        offset_y = int(-r * 0.10 * t)
        color = (
            min(255, int(base_color[0] * factor_r + rim_color[0] * (1 - factor_r) * 0.4)),
            min(255, int(base_color[1] * factor_g + rim_color[1] * (1 - factor_g) * 0.4)),
            min(255, int(base_color[2] * factor_b + rim_color[2] * (1 - factor_b) * 0.4)),
            transparency,
        )
        pygame.draw.circle(surf, color,
                           (cx + offset_x, cy + offset_y), i)


def _draw_shine(surf: pygame.Surface,
                cx: int, cy: int, r: int) -> None:
    """Brillo especular: elipse blanca semi-transparente arriba-izquierda."""
    shine_surf = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    ex = int(cx - r * 0.28)
    ey = int(cy - r * 0.30)
    # Elipse principal
    pygame.draw.ellipse(shine_surf,
                        (255, 255, 255, 160),
                        pygame.Rect(ex - int(r * 0.28),
                                    ey - int(r * 0.18),
                                    int(r * 0.56),
                                    int(r * 0.36)))
    # Punto de brillo más pequeño y más brillante
    pygame.draw.circle(shine_surf,
                       (255, 255, 255, 220),
                       (int(cx - r * 0.22), int(cy - r * 0.26)),
                       max(2, int(r * 0.12)))
    surf.blit(shine_surf, (0, 0))


def _draw_rim(surf: pygame.Surface,
              cx: int, cy: int, r: int,
              rim_color: tuple) -> None:
    """Borde sutil para definir el contorno de la esfera."""
    pygame.draw.circle(surf,
                       (*rim_color[:3], 100),
                       (cx, cy), r, 2)


# ─────────────────────────────────────────────
#  Función principal: crear canica
# ─────────────────────────────────────────────

def create_marble(size: int,
                  base_color: tuple,
                  swirl1_color: tuple,
                  swirl2_color: tuple,
                  rim_color: tuple,
                  transparency: int = 200,
                  seed: int = 42) -> pygame.Surface:
    """
    Crea una canica de vidrio soplado estilo boliviano.

    Parámetros:
        size          : diámetro en píxeles (la surface es size×size)
        base_color    : color dominante de la esfera (RGB)
        swirl1_color  : color del remolino principal (RGB)
        swirl2_color  : color del remolino secundario (RGB)
        rim_color     : color del borde/sombra (RGB)
        transparency  : alpha de la base (0=invisible, 255=opaco)
        seed          : semilla para variaciones de swirl

    Retorna:
        pygame.Surface con SRCALPHA (puede sobreponerse a cualquier fondo)
    """
    rng = random.Random(seed)
    surf = _new_surface(size)
    cx, cy, r = size // 2, size // 2, size // 2 - 2

    # 1. Esfera base con gradiente 3D
    _draw_marble_base(surf, cx, cy, r, base_color, rim_color, transparency)

    # 2. Remolino principal (swirl grande, tipo S)
    t_offset = rng.uniform(0.1, 0.5)
    _draw_swirl_path(surf, cx, cy, r * 0.82,
                     swirl1_color, 155,
                     t_start=math.pi * (0.1 + t_offset),
                     t_end=math.pi * (1.9 + t_offset),
                     width_factor=0.32)

    # 3. Remolino secundario (más delgado, rotado)
    t_offset2 = rng.uniform(0.3, 0.8)
    _draw_swirl_path(surf, cx + int(r * 0.08), cy - int(r * 0.06),
                     r * 0.65,
                     swirl2_color, 120,
                     t_start=math.pi * (0.5 + t_offset2),
                     t_end=math.pi * (1.5 + t_offset2),
                     width_factor=0.22)

    # 4. Puntos internos brillantes (burbujas de vidrio)
    bubble_positions = [
        (cx - int(r * 0.20), cy + int(r * 0.30)),
        (cx + int(r * 0.35), cy + int(r * 0.10)),
        (cx - int(r * 0.10), cy + int(r * 0.50)),
    ]
    for bx, by in bubble_positions:
        if math.hypot(bx - cx, by - cy) < r * 0.85:
            pygame.draw.circle(surf,
                               (*swirl1_color[:3], 80),
                               (bx, by),
                               max(2, size // 18))

    # 5. Borde
    _draw_rim(surf, cx, cy, r, rim_color)

    # 6. Brillo especular (encima de todo)
    _draw_shine(surf, cx, cy, r)

    return surf


# ─────────────────────────────────────────────
#  Hoyo central
# ─────────────────────────────────────────────

def create_hole(size: int = 34) -> pygame.Surface:
    """
    Hoyo central del tablero: círculo negro con anillo verde
    y efecto de profundidad (círculos concéntricos oscuros).
    """
    surf = _new_surface(size)
    cx, cy = size // 2, size // 2
    r = size // 2 - 2

    # Sombra exterior (aura oscura)
    for i in range(r + 4, r, -1):
        alpha = int(120 * (1 - (i - r) / 4))
        pygame.draw.circle(surf, (0, 0, 0, alpha), (cx, cy), i)

    # Relleno negro profundo con gradiente
    for i in range(r, 0, -1):
        t = i / r
        darkness = int(20 * t)
        pygame.draw.circle(surf, (darkness, darkness, darkness, 240),
                           (cx, cy), i)

    # Anillo verde (identificador de meta)
    pygame.draw.circle(surf,
                       (*PALETTE["hole_ring"], 220),
                       (cx, cy), r, 3)

    # Anillo interior más oscuro
    pygame.draw.circle(surf,
                       (15, 80, 55, 180),
                       (cx, cy), r - 5, 2)

    # Punto central (agujero real)
    pygame.draw.circle(surf, (0, 0, 0, 255),
                       (cx, cy), max(3, r // 3))

    # Mini brillo (reflejo de luz en el borde del hoyo)
    pygame.draw.circle(surf,
                       (80, 200, 140, 100),
                       (cx - r // 3, cy - r // 3),
                       max(2, r // 5))

    return surf


# ─────────────────────────────────────────────
#  Roca / obstáculo
# ─────────────────────────────────────────────

def create_rock(size: int = 32, seed: int = 7) -> pygame.Surface:
    """
    Roca irregular para niveles 2 y 3.
    Forma poligonal asimétrica con textura de líneas.
    """
    rng = random.Random(seed)
    surf = _new_surface(size)
    cx, cy = size // 2, size // 2
    r = size // 2 - 3

    # Polígono irregular (8 vértices con ruido radial)
    n_sides = 8
    points = []
    for i in range(n_sides):
        angle = 2 * math.pi * i / n_sides
        radius = r * (0.75 + rng.uniform(0, 0.25))
        px = cx + radius * math.cos(angle)
        py = cy + radius * math.sin(angle)
        points.append((int(px), int(py)))

    # Relleno base
    pygame.draw.polygon(surf, (*PALETTE["rock"], 230), points)

    # Cara iluminada (arriba-izquierda, más clara)
    lit_pts = [points[0], points[1], (cx, cy)]
    pygame.draw.polygon(surf, (*PALETTE["rock_dark"], 60), lit_pts)

    # Grietas decorativas
    for _ in range(3):
        angle = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(r * 0.3, r * 0.6)
        x1 = cx + int(rng.uniform(-r * 0.3, r * 0.3))
        y1 = cy + int(rng.uniform(-r * 0.3, r * 0.3))
        x2 = x1 + int(length * math.cos(angle))
        y2 = y1 + int(length * math.sin(angle))
        pygame.draw.line(surf, (*PALETTE["rock_dark"], 180), (x1, y1), (x2, y2), 1)

    # Borde
    pygame.draw.polygon(surf, (*PALETTE["rock_dark"], 200), points, 2)

    # Brillo sutil
    pygame.draw.circle(surf,
                       (180, 170, 150, 60),
                       (cx - r // 3, cy - r // 3),
                       max(2, r // 4))

    return surf


# ─────────────────────────────────────────────
#  Tile de tierra (fondo del tablero)
# ─────────────────────────────────────────────

def create_dirt_tile(size: int = 64, seed: int = 0) -> pygame.Surface:
    """
    Tile de tierra boliviana: base marrón arenosa con variaciones
    de color pixel a pixel para textura orgánica sin imágenes.
    """
    rng = random.Random(seed)
    surf = pygame.Surface((size, size))

    base = PALETTE["dirt_base"]
    dark = PALETTE["dirt_dark"]
    light = PALETTE["dirt_light"]

    # Relleno base
    surf.fill(base)

    # Ruido de color por zona (bloques 8×8 para look pixel art)
    block = 8
    for by in range(0, size, block):
        for bx in range(0, size, block):
            t = rng.random()
            if t < 0.18:
                col = dark
            elif t < 0.38:
                col = light
            else:
                # Variación leve del base
                dr = rng.randint(-12, 12)
                dg = rng.randint(-10, 10)
                db = rng.randint(-8, 8)
                col = (
                    max(0, min(255, base[0] + dr)),
                    max(0, min(255, base[1] + dg)),
                    max(0, min(255, base[2] + db)),
                )
            rect = pygame.Rect(bx, by, block, block)
            pygame.draw.rect(surf, col, rect)

    # Piedrecitas pequeñas (puntos oscuros dispersos)
    for _ in range(size // 4):
        px = rng.randint(0, size - 1)
        py = rng.randint(0, size - 1)
        surf.set_at((px, py), dark)

    return surf


def create_dirt_background(width: int, height: int,
                           cell_size: int = 64) -> pygame.Surface:
    """
    Fondo completo del tablero rellenando con tiles de tierra.
    Cada tile tiene seed diferente para variedad visual.
    """
    surf = pygame.Surface((width, height))
    cols = (width  // cell_size) + 2
    rows = (height // cell_size) + 2
    for row in range(rows):
        for col in range(cols):
            tile = create_dirt_tile(cell_size, seed=row * 31 + col * 17)
            surf.blit(tile, (col * cell_size, row * cell_size))
    return surf


# ─────────────────────────────────────────────
#  Partícula de animación
# ─────────────────────────────────────────────

def create_particle(color: tuple,
                    size: int = 6,
                    alpha: int = 220) -> pygame.Surface:
    """
    Partícula pequeña para la animación de captura.
    Círculo con brillo central.
    """
    surf = _new_surface(size)
    cx = cy = size // 2
    r = size // 2 - 1
    pygame.draw.circle(surf, (*color[:3], alpha), (cx, cy), r)
    # Mini brillo
    if r > 2:
        pygame.draw.circle(surf, (255, 255, 255, 180),
                           (cx - 1, cy - 1), max(1, r // 2))
    return surf


# ─────────────────────────────────────────────
#  Registro central de sprites (SpriteSheet)
# ─────────────────────────────────────────────

class SpriteSheet:
    """
    Contenedor que inicializa y almacena todos los sprites del juego.
    Se instancia una sola vez en renderer.py.

    Sprites disponibles:
        .marble_A1       Surface 40×40 — canica disparadora Agente 1
        .marble_A2       Surface 40×40 — canica disparadora Agente 2
        .ball_A1[i]      list[Surface] — bolitas equipo 1 (5 variantes, 28×28)
        .ball_A2[i]      list[Surface] — bolitas equipo 2 (5 variantes, 28×28)
        .hole            Surface 34×34 — hoyo central
        .rock            Surface 32×32 — obstáculo
        .dirt_bg         Surface (width × height) — fondo del tablero
        .particle_A1     Surface 6×6  — partícula captura A1
        .particle_A2     Surface 6×6  — partícula captura A2
    """

    def __init__(self, board_pixel_width: int = 640,
                 board_pixel_height: int = 640):
        # ── Canicas disparadoras (grandes)
        self.marble_A1 = create_marble(
            size=40,
            base_color=PALETTE["A1_base"],
            swirl1_color=PALETTE["A1_swirl1"],
            swirl2_color=PALETTE["A1_swirl2"],
            rim_color=PALETTE["A1_rim"],
            transparency=210,
            seed=1,
        )
        self.marble_A2 = create_marble(
            size=40,
            base_color=PALETTE["A2_base"],
            swirl1_color=PALETTE["A2_swirl1"],
            swirl2_color=PALETTE["A2_swirl2"],
            rim_color=PALETTE["A2_rim"],
            transparency=210,
            seed=2,
        )

        # ── Bolitas de juego (medianas, 5 variantes por equipo)
        self.ball_A1 = [
            create_marble(
                size=28,
                base_color=PALETTE["B1_base"],
                swirl1_color=PALETTE["B1_swirl1"],
                swirl2_color=PALETTE["B1_swirl2"],
                rim_color=PALETTE["B1_rim"],
                transparency=205,
                seed=10 + i,
            )
            for i in range(5)
        ]
        self.ball_A2 = [
            create_marble(
                size=28,
                base_color=PALETTE["B2_base"],
                swirl1_color=PALETTE["B2_swirl1"],
                swirl2_color=PALETTE["B2_swirl2"],
                rim_color=PALETTE["B2_rim"],
                transparency=205,
                seed=20 + i,
            )
            for i in range(5)
        ]

        # ── Hoyo, roca, fondo
        self.hole   = create_hole(size=34)
        self.rock   = create_rock(size=32, seed=7)
        self.dirt_bg = create_dirt_background(
            board_pixel_width, board_pixel_height
        )

        # ── Partículas de captura
        self.particle_A1 = create_particle(PALETTE["A1_swirl1"], size=7)
        self.particle_A2 = create_particle(PALETTE["A2_swirl1"], size=7)


# ─────────────────────────────────────────────
#  Test visual standalone
# ─────────────────────────────────────────────

def _preview():
    """
    Muestra todos los sprites en una ventana pygame para verificar visualmente.
    Ejecutar directamente:  python assets.py
    """
    pygame.init()
    W, H = 640, 260
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Canicas RL — Preview de assets")
    clock  = pygame.time.Clock()

    sprites = SpriteSheet(W, H)
    bg = create_dirt_background(W, H, 64)

    # Descripción de sprites a mostrar
    items = [
        (sprites.marble_A1,    60,  80, "Disparadora A1 (40px)"),
        (sprites.marble_A2,   140,  80, "Disparadora A2 (40px)"),
        (sprites.ball_A1[0],  220,  86, "Bolita A1 (28px)"),
        (sprites.ball_A1[2],  268,  86, "Bolita A1 var"),
        (sprites.ball_A2[0],  320,  86, "Bolita A2 (28px)"),
        (sprites.ball_A2[3],  368,  86, "Bolita A2 var"),
        (sprites.hole,        430,  83, "Hoyo (34px)"),
        (sprites.rock,        490,  84, "Roca (32px)"),
    ]

    font = pygame.font.SysFont("monospace", 11)

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        screen.blit(bg, (0, 0))

        # Panel semitransparente
        panel = pygame.Surface((W, H), pygame.SRCALPHA)
        panel.fill((20, 15, 10, 120))
        screen.blit(panel, (0, 0))

        title = font.render("assets.py — todos los sprites generados sin imágenes externas",
                            True, (230, 210, 170))
        screen.blit(title, (10, 12))

        for surf, x, y, label in items:
            # Sombra bajo la canica
            shadow = pygame.Surface((surf.get_width(), 8), pygame.SRCALPHA)
            pygame.draw.ellipse(shadow, (0, 0, 0, 80),
                                (0, 0, surf.get_width(), 8))
            screen.blit(shadow,
                        (x - surf.get_width() // 2,
                         y + surf.get_height() // 2 + 2))
            screen.blit(surf,
                        (x - surf.get_width() // 2,
                         y - surf.get_height() // 2))
            lbl = font.render(label, True, (220, 200, 160))
            screen.blit(lbl, (x - lbl.get_width() // 2, y + surf.get_height() // 2 + 12))

        # Muestra las 5 variantes de bolitas A1 juntas
        row_label = font.render("5 variantes de bolita A1:", True, (200, 230, 200))
        screen.blit(row_label, (20, 170))
        for i, b in enumerate(sprites.ball_A1):
            screen.blit(b, (20 + i * 40, 185))

        row_label2 = font.render("5 variantes de bolita A2:", True, (230, 200, 200))
        screen.blit(row_label2, (240, 170))
        for i, b in enumerate(sprites.ball_A2):
            screen.blit(b, (240 + i * 40, 185))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    _preview()
