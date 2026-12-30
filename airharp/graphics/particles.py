"""Glowing sparks: thrown off strings when plucked, drifting down and fading out.

Particles live in flat numpy arrays so hundreds of them cost one vector step per frame.
"""

import cv2
import numpy as np

from airharp.config.settings import ParticleSettings
from airharp.instrument.geometry import normal

WHITE = np.array([255.0, 255.0, 255.0])


class ParticleSystem:
    def __init__(self, settings: ParticleSettings, rng: np.random.Generator | None = None) -> None:
        self.settings = settings
        self.rng = rng or np.random.default_rng()
        self.position = np.empty((0, 2))
        self.velocity = np.empty((0, 2))
        self.age = np.empty(0)
        self.life = np.empty(0)
        self.color = np.empty((0, 3))

    def __len__(self) -> int:
        return len(self.age)

    def emit_along(
        self,
        start: np.ndarray,
        end: np.ndarray,
        count: int,
        color: tuple[int, int, int],
        strength: float = 1.0,
    ) -> None:
        """Spawn sparks spread along a segment, flung out on both sides of it."""
        if count <= 0:
            return
        rng, settings = self.rng, self.settings
        along = rng.random((count, 1))
        side = rng.choice((-1.0, 1.0), (count, 1))
        speed = settings.speed * strength
        fling = normal(start, end) * side * rng.random((count, 1)) * speed
        jitter = rng.normal(0.0, 0.3 * speed + 20.0, (count, 2))
        whiteness = rng.random((count, 1))
        self.position = np.vstack([self.position, start + (end - start) * along])
        self.velocity = np.vstack([self.velocity, fling + jitter])
        self.age = np.concatenate([self.age, np.zeros(count)])
        self.life = np.concatenate([self.life, settings.lifetime * rng.uniform(0.3, 1.0, count)])
        self.color = np.vstack(
            [self.color, np.asarray(color) * (1 - whiteness) + WHITE * whiteness]
        )
        self.keep(slice(-settings.capacity, None))

    def emit_rate(
        self, start: np.ndarray, end: np.ndarray, rate: float, elapsed: float, color: tuple
    ) -> None:
        """Spawn sparks at an average rate per second, so ambient shimmer is frame-rate free."""
        self.emit_along(start, end, int(self.rng.poisson(rate * elapsed)), color, 0.25)

    def update(self, elapsed: float) -> None:
        self.velocity *= np.exp(-self.settings.drag * elapsed)
        self.velocity[:, 1] += self.settings.gravity * elapsed
        self.position += self.velocity * elapsed
        self.age += elapsed
        self.keep(self.age < self.life)

    def keep(self, selection: slice | np.ndarray) -> None:
        self.position = self.position[selection]
        self.velocity = self.velocity[selection]
        self.age = self.age[selection]
        self.life = self.life[selection]
        self.color = self.color[selection]

    def draw(self, layer: np.ndarray) -> None:
        """Each spark is a short streak along its motion, dimming as it ages."""
        fade = (1 - self.age / self.life)[:, None]
        heads = self.position.astype(np.int32)
        tails = (self.position - self.velocity * self.settings.streak).astype(np.int32)
        colors = (self.color * fade).astype(int).tolist()
        for head, tail, color in zip(heads, tails, colors, strict=True):
            cv2.line(layer, tail, head, color, 1, cv2.LINE_AA)
