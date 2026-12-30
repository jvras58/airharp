"""Scale, string creation by pinching and plucks by fingertip crossing."""

import numpy as np
import pytest
from conftest import make_fist, make_hand

from airharp.instrument.geometry import crossing, distance_to_segment, normal
from airharp.instrument.harp import Harp
from airharp.instrument.scale import note_for_length, note_frequency
from airharp.tracking.hands import Hand


def test_scale_spans_24_notes_from_c2(settings):
    harp = settings.harp
    assert note_frequency(0, harp) == pytest.approx(65.41)
    assert note_frequency(2, harp) == pytest.approx(65.41 * 2 ** (3 / 12))
    assert note_frequency(5, harp) == pytest.approx(2 * 65.41)
    frequencies = [note_frequency(n, harp) for n in range(harp.note_count)]
    assert frequencies == sorted(frequencies)


def test_longer_string_is_lower(settings):
    harp = settings.harp
    assert note_for_length(1280, 1280, harp) == 0
    assert note_for_length(60, 1280, harp) == harp.note_count - 1
    assert note_for_length(900, 1280, harp) < note_for_length(300, 1280, harp)


def test_crossing():
    a, b = np.array([5.0, -5.0]), np.array([5.0, 5.0])
    assert crossing(a, b, np.array([0.0, 0.0]), np.array([10.0, 0.0])) == pytest.approx(0.5)
    assert crossing(a, b, np.array([0.0, 10.0]), np.array([10.0, 10.0])) is None


def test_pinch_then_release_leaves_a_string(settings):
    harp = Harp(settings.harp, longest=1280)
    pinched = [make_hand("Left", (200, 300), True), make_hand("Right", (900, 300), True)]
    harp.update(pinched, 0.0)
    assert harp.draft is not None
    harp.update([make_hand("Left", (200, 300), False), make_hand("Right", (900, 300), False)], 0.5)
    assert harp.draft is None
    assert len(harp.strings) == 1


def test_one_pinch_makes_no_string_by_default(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.update([make_hand("Right", (200, 300), True)], 0.0)
    assert harp.draft is None


def test_one_hand_drags_a_string_that_is_already_playable(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.one_hand = True
    harp.update([make_hand("Right", (200, 300), True)], 0.0)
    harp.update([make_hand("Right", (500, 300), True), make_hand("Left", (350, 200), False)], 0.1)
    short_note = harp.draft.note
    harp.update([make_hand("Right", (900, 300), True), make_hand("Left", (350, 200), False)], 0.2)
    assert harp.draft.note < short_note
    plucks = harp.update(
        [make_hand("Right", (900, 300), True), make_hand("Left", (350, 400), False)], 0.25
    )
    assert [pluck.string for pluck in plucks] == [harp.draft]
    harp.update([make_hand("Right", (900, 300), False)], 0.6)
    assert harp.draft is None
    assert len(harp.strings) == 1


def test_only_the_builder_hand_makes_strings_in_one_hand_mode(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.one_hand = True
    harp.update([make_hand("Left", (200, 300), True), make_hand("Left", (900, 300), True)], 0.0)
    assert harp.draft is None


def test_a_hand_labelled_with_the_builder_side_does_not_steal_the_draft(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.one_hand = True
    harp.update([make_hand("Right", (200, 300), True)], 0.0)
    harp.update([make_hand("Right", (700, 300), True)], 0.03)
    harp.update([make_hand("Right", (700, 300), True), make_hand("Right", (300, 600), True)], 0.06)
    assert harp.draft.end.tolist() == [700, 300]


def test_the_holding_hand_does_not_pluck_its_own_draft(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.one_hand = True
    harp.update([make_hand("Right", (200, 300), True)], 0.0)
    holding = make_hand("Right", (900, 300), True)
    harp.update([holding], 0.03)
    above, below = holding.points.copy(), holding.points.copy()
    above[12], below[12] = (550, 200), (550, 400)
    harp.update([Hand(side="Right", points=above)], 0.06)
    assert harp.update([Hand(side="Right", points=below)], 0.09) == []


def test_a_brief_tracking_loss_keeps_the_grip(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.one_hand = True
    harp.update([make_hand("Right", (200, 300), True)], 0.0)
    harp.update([make_hand("Right", (600, 300), True)], 0.1)
    harp.update([], 0.15)
    harp.update([make_hand("Right", (700, 300), False)], 0.2)
    harp.update([make_hand("Right", (900, 300), True)], 0.3)
    assert harp.draft.start.tolist() == [200, 300]
    assert harp.draft.end.tolist() == [900, 300]
    harp.update([], 0.3 + settings.harp.release_delay + 0.01)
    assert harp.draft is None
    assert len(harp.strings) == 1


def test_letting_go_with_one_hand_keeps_the_string(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.update([make_hand("Left", (200, 300), True), make_hand("Right", (900, 300), True)], 0.0)
    harp.update([make_hand("Left", (200, 300), False), make_hand("Right", (900, 300), True)], 0.5)
    assert harp.draft is None
    assert len(harp.strings) == 1


def test_short_pinch_makes_no_string(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.update([make_hand("Left", (500, 300), True), make_hand("Right", (530, 300), True)], 0.0)
    harp.update([], 0.5)
    assert harp.draft is None
    assert not harp.strings


def test_flick_plays_the_string_once(strung_harp):
    strung_harp.update([make_hand("Right", (500, 200), False)], 0.1)
    plucks = strung_harp.update([make_hand("Right", (500, 400), False)], 0.15)
    assert len(plucks) == 1
    assert plucks[0].speed == pytest.approx(200 / 0.05)
    assert 0 < plucks[0].velocity <= 1


def test_slow_drift_does_not_play(strung_harp):
    strung_harp.update([make_hand("Right", (500, 299), False)], 1.0)
    assert not strung_harp.update([make_hand("Right", (500, 301), False)], 2.0)


def test_normal_of_a_point_is_zero():
    point = np.array([5.0, 5.0])
    assert normal(point, point).tolist() == [0, 0]


def test_distance_to_segment():
    a, b = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    assert distance_to_segment(np.array([5.0, 3.0]), a, b) == pytest.approx(3.0)
    assert distance_to_segment(np.array([14.0, 3.0]), a, b) == pytest.approx(5.0)


def test_fist_is_detected():
    assert make_fist("Right", (500, 300)).is_fist
    assert not make_hand("Right", (500, 300), False).is_fist


def test_fist_erases_only_the_string_it_touches(eraser_harp):
    eraser_harp.add_string(np.array([200.0, 600.0]), np.array([900.0, 600.0]))
    kept = eraser_harp.strings[1]
    eraser_harp.update([make_fist("Right", (500, 300))], 0.1)
    assert len(eraser_harp.erased) == 1
    assert eraser_harp.strings == [kept]
    assert len(eraser_harp.erasers) == 1


def test_fist_sweep_erases_without_playing(eraser_harp):
    eraser_harp.update([make_fist("Right", (500, 150))], 0.1)
    plucks = eraser_harp.update([make_fist("Right", (500, 450))], 0.15)
    assert not plucks
    assert not eraser_harp.strings


def test_two_fists_do_not_start_a_string(settings):
    harp = Harp(settings.harp, longest=1280)
    harp.eraser_on = True
    harp.update([make_fist("Left", (200, 300)), make_fist("Right", (900, 300))], 0.0)
    assert harp.draft is None


def test_fist_does_nothing_while_eraser_is_off(strung_harp):
    strung_harp.update([make_fist("Right", (500, 300))], 0.1)
    assert len(strung_harp.strings) == 1
    assert not strung_harp.erasers


def test_hands_labelled_with_the_same_side_do_not_pluck(strung_harp):
    above, below = make_hand("Right", (400, 120), False), make_hand("Right", (420, 520), False)
    strung_harp.update([above, below], 1.0)
    assert strung_harp.update([below, above], 1.03) == []
    assert strung_harp.update([make_hand("Right", (400, 120), False)], 1.06) == []


def test_fists_labelled_with_the_same_side_do_not_sweep(eraser_harp):
    above, below = make_fist("Right", (400, 120)), make_fist("Right", (420, 520))
    eraser_harp.update([above, below], 1.0)
    eraser_harp.update([below, above], 1.03)
    assert len(eraser_harp.strings) == 1
