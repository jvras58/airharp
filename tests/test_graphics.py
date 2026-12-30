"""Particles and frame composition."""

import numpy as np
from conftest import make_fist, make_hand

from airharp.graphics.particles import ParticleSystem
from airharp.graphics.scene import Scene
from airharp.graphics.strings import draw_names
from airharp.instrument.harp import Harp, Pluck


def test_particles_spawn_fall_and_expire(settings):
    particles = ParticleSystem(settings.particles, np.random.default_rng(0))
    particles.emit_along(np.array([0.0, 100.0]), np.array([200.0, 100.0]), 50, (255, 0, 0))
    assert len(particles) == 50
    start_y = particles.position[:, 1].mean()
    particles.update(0.3)
    assert particles.position[:, 1].mean() > start_y
    particles.update(settings.particles.lifetime)
    assert len(particles) == 0


def test_particles_respect_capacity(settings):
    particles = ParticleSystem(settings.particles)
    for _ in range(20):
        particles.emit_along(np.zeros(2), np.array([100.0, 0.0]), 500, (0, 255, 0))
    assert len(particles) == settings.particles.capacity


def test_pluck_throws_sparks_and_frame_is_drawn(settings, strung_harp):
    scene = Scene(settings.particles, settings.display)
    string = strung_harp.strings[0]
    scene.update(strung_harp, [], 0.0)
    scene.update(strung_harp, [Pluck(string=string, speed=4000, velocity=1.0)], 0.03)
    assert len(scene.particles) >= settings.particles.per_pluck
    assert scene.log[-1] == "flick 4000 px/s"
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene.draw(frame, [make_hand("Right", (500, 500), False)], strung_harp, 0.05)
    assert frame.any()


def test_erasing_throws_sparks_and_draws_the_eraser_ring(settings, eraser_harp):
    scene = Scene(settings.particles, settings.display)
    scene.update(eraser_harp, [], 0.0)
    fist = make_fist("Right", (500, 300))
    eraser_harp.update([fist], 0.03)
    scene.update(eraser_harp, [], 0.03)
    assert len(scene.particles) >= settings.particles.per_pluck
    assert scene.log[-1].startswith("erase")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene.draw(frame, [fist], eraser_harp, 0.05)
    assert frame.any()


def test_hidden_overlays_leave_the_frame_clean(settings):
    settings.display.show_hands = False
    settings.display.show_panel = False
    settings.display.show_menu = False
    scene = Scene(settings.particles, settings.display)
    harp = Harp(settings.harp, longest=1280)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene.draw(frame, [make_hand("Right", (500, 500), False)], harp, 0.0)
    assert not frame.any()


def test_menu_lights_the_keys_that_are_on(settings, strung_harp):
    scene = Scene(settings.particles, settings.display)
    menu = {key: active for key, _, active in scene.menu(strung_harp)}
    assert menu == {
        "e": False,
        "o": False,
        "s": True,
        "c": True,
        "h": True,
        "p": True,
        "m": True,
        "q": True,
    }
    strung_harp.eraser_on = True
    strung_harp.one_hand = True
    scene.show_hands = False
    menu = {key: active for key, _, active in scene.menu(strung_harp)}
    assert menu["e"]
    assert menu["o"]
    assert not menu["h"]


def test_menu_is_drawn_at_the_bottom(settings):
    settings.display.show_hands = False
    settings.display.show_panel = False
    scene = Scene(settings.particles, settings.display)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene.draw(frame, [], Harp(settings.harp, longest=1280), 0.0)
    assert frame[-50:].any()
    assert not frame[:-50].any()


def test_each_string_is_named_just_above_it(strung_harp):
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_names(frame, strung_harp.strings)
    rows, columns = np.nonzero(frame.any(axis=2))
    assert rows.max() < 300
    assert 500 < columns.mean() < 600
