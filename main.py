"""Air harp: pinch with both hands to stretch a string, flick a fingertip across it to play.

Keys: e turns the fist eraser on or off, c clears the strings, h shows or hides the hand
skeletons, p the log panel, m the key menu, q or Esc quits. With a composer model configured,
a asks the agent to continue what you played, and any line typed in the terminal is a request.
"""

import time

import cv2

from airharp.composer.studio import AGENT_VELOCITY
from airharp.composer.worker import CONTINUE_PROMPT, start_composer
from airharp.config.settings import Settings
from airharp.graphics.scene import Scene
from airharp.instrument.harp import Harp
from airharp.instrument.scale import note_frequency
from airharp.sound.mixer import Mixer
from airharp.sound.synth import pluck
from airharp.tracking.hands import HandTracker

WINDOW = "air harp"
QUIT_KEYS = (ord("q"), 27)
CLEAR_KEY = ord("c")
ERASER_KEY = ord("e")
HANDS_KEY = ord("h")
PANEL_KEY = ord("p")
MENU_KEY = ord("m")
AGENT_KEY = ord("a")


def open_camera(settings: Settings) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(settings.camera.index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, settings.camera.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.camera.height)
    if not camera.isOpened():
        raise SystemExit(f"could not open camera {settings.camera.index}")
    return camera


def run(settings: Settings) -> None:
    camera = open_camera(settings)
    tracker = HandTracker(settings.tracking)
    harp = Harp(settings.harp, longest=camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    scene = Scene(settings.particles, settings.display)
    composer = start_composer(settings, camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scene.agent_enabled = composer is not None
    if composer:
        print("composer ready: type a request here, or press a in the window to continue you")
    try:
        with Mixer(settings.synth) as mixer:
            while True:
                ok, frame = camera.read()
                if not ok:
                    break
                if settings.camera.mirror:
                    frame = cv2.flip(frame, 1)
                now = time.monotonic()
                hands = tracker.detect(frame, now)
                plucks = harp.update(hands, now)
                for event in plucks:
                    mixer.play(pluck(event.string.frequency, event.velocity, settings.synth))
                    if composer:
                        composer.studio.record(event.string.note, now)
                if composer:
                    for note in composer.studio.step(harp, now):
                        frequency = note_frequency(note, settings.harp)
                        mixer.play(pluck(frequency, AGENT_VELOCITY, settings.synth))
                    scene.agent_busy = composer.busy
                scene.update(harp, plucks, now)
                scene.draw(frame, hands, harp, now)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in QUIT_KEYS:
                    break
                if key == CLEAR_KEY:
                    harp.strings.clear()
                if key == ERASER_KEY:
                    harp.eraser_on = not harp.eraser_on
                if key == HANDS_KEY:
                    scene.show_hands = not scene.show_hands
                if key == PANEL_KEY:
                    scene.show_panel = not scene.show_panel
                if key == MENU_KEY:
                    scene.show_menu = not scene.show_menu
                if key == AGENT_KEY and composer:
                    composer.ask(CONTINUE_PROMPT)
    finally:
        tracker.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run(Settings())
