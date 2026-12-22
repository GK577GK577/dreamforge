"""Starfall: a vectorised 32x32 pixel game used to stress-test a world model."""
import numpy as np

SIZE, SLOTS, LIVES, MAX_STEPS = 32, 3, 3, 300
SHIP_Y, SHIP_HALF, SHIP_SPEED = 28, 2, 2
ACTIONS = 3  # stay, left, right
BG, SHIP, STAR, METEOR, LIFE = (np.array(c, np.uint8) for c in (
    (8, 10, 32), (90, 200, 255), (255, 215, 60), (255, 70, 60), (80, 230, 120)))


class Starfall:
    """N parallel games. Following Dreamer's convention, a finished game returns its final
    frame with last=True; the next step ignores the action and returns first=True."""

    def __init__(self, n=1, seed=0, spawn_p=0.15):
        self.n, self.spawn_p = n, spawn_p
        self.rng = np.random.default_rng(seed)
        self.ship = np.zeros(n, int)
        self.lives = np.zeros(n, int)
        self.t = np.zeros(n, int)
        self.active = np.zeros((n, SLOTS), bool)
        self.star = np.zeros((n, SLOTS), bool)
        self.x, self.y, self.dx, self.vy = (np.zeros((n, SLOTS), int) for _ in range(4))
        self.done = np.ones(n, bool)

    def reset(self):
        self.done[:] = True
        return self.step(np.zeros(self.n, int))

    def _reset(self, m):
        k = int(m.sum())
        self.ship[m] = self.rng.integers(SHIP_HALF, SIZE - SHIP_HALF, k)
        self.lives[m], self.t[m], self.active[m] = LIVES, 0, False

    def step(self, action):
        first = self.done.copy()
        live = ~first
        if first.any():
            self._reset(first)
        move = np.array([0, -SHIP_SPEED, SHIP_SPEED])[np.asarray(action)]
        self.ship = np.where(live, np.clip(self.ship + move, SHIP_HALF, SIZE - 1 - SHIP_HALF), self.ship)
        self.t += live

        mv = self.active & live[:, None]
        self.y += self.vy * mv
        self.x += self.dx * mv
        over = (self.x < 1) | (self.x > SIZE - 2)
        self.dx = np.where(over & mv, -self.dx, self.dx)
        self.x = np.clip(self.x, 1, SIZE - 2)

        # x and y are sprite centres, so 3px sprites touch the 5px ship within 3 columns.
        hit = mv & (self.y + 1 >= SHIP_Y) & (np.abs(self.x - self.ship[:, None]) <= SHIP_HALF + 1)
        stars, meteors = (hit & self.star).sum(1), (hit & ~self.star).sum(1)
        self.active &= ~hit & (self.y <= SIZE - 2)
        self.lives = np.maximum(self.lives - meteors, 0)
        reward = (stars - meteors).astype(np.float32)

        spawn = live & (self.rng.random(self.n) < self.spawn_p) & ~self.active.all(1)
        i = np.flatnonzero(spawn)
        if len(i):
            s = np.argmin(self.active[i], 1)
            self.active[i, s] = True
            self.star[i, s] = self.rng.random(len(i)) < 0.5
            self.x[i, s] = self.rng.integers(1, SIZE - 1, len(i))
            self.y[i, s] = 4
            self.dx[i, s] = self.rng.integers(-1, 2, len(i))
            self.vy[i, s] = self.rng.integers(1, 3, len(i))

        terminal = live & (self.lives == 0)
        self.done = terminal | (live & (self.t >= MAX_STEPS))
        return dict(obs=self.render(), reward=reward, first=first, terminal=terminal, last=self.done.copy())

    def render(self):
        img = np.broadcast_to(BG, (self.n, SIZE, SIZE, 3)).copy()
        e = np.arange(self.n)
        for l in range(LIVES):
            on = self.lives > l
            img[on, 0:2, 1 + 4 * l:4 + 4 * l] = LIFE
        for s in range(SLOTS):
            i = np.flatnonzero(self.active[:, s])
            col = np.where(self.star[i, s, None], STAR, METEOR)
            for oy in (-1, 0, 1):
                for ox in (-1, 0, 1):
                    img[i, self.y[i, s] + oy, self.x[i, s] + ox] = col
        for ox in range(-SHIP_HALF, SHIP_HALF + 1):
            img[e, SHIP_Y + 1:SHIP_Y + 3, self.ship + ox] = SHIP
        img[e, SHIP_Y, self.ship] = SHIP
        return img


def heuristic(env):
    """Reference policy that cheats by reading true state: score each move by simulating
    every object's landing column, chasing reachable stars and dodging meteors."""
    out = np.zeros(env.n, int)
    for i in range(env.n):
        best = -1e9
        for a, m in enumerate((0, -SHIP_SPEED, SHIP_SPEED)):
            sx, score = np.clip(env.ship[i] + m, SHIP_HALF, SIZE - 1 - SHIP_HALF), -0.01 * (a > 0)
            for s in np.flatnonzero(env.active[i]):
                k = max(0, -(-(SHIP_Y - 1 - env.y[i, s]) // env.vy[i, s]))
                p = (env.x[i, s] - 1 + env.dx[i, s] * k) % 60  # reflect within [1, 30]
                gap = abs((p if p <= 29 else 60 - p) + 1 - sx)
                if env.star[i, s]:
                    if gap - 3 <= SHIP_SPEED * k:
                        score += (3 - 0.05 * max(gap - 2, 0)) / (1 + 0.15 * k)
                elif gap <= 4 and k <= 6:
                    score -= (5 - gap) * 2 / (1 + 0.3 * k)
            if score > best:
                best, out[i] = score, a
    return out
