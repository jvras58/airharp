"""Runs the composer agent on a background thread, fed from the terminal and the a key.

The conversation history is kept between requests, so the agent remembers the session.
"""

import queue
import sys
import threading

from pydantic_ai import ModelMessage
from pydantic_ai.models import Model

from airharp.composer.agent import build_model, composer
from airharp.composer.studio import Studio
from airharp.config.settings import Settings

CONTINUE_PROMPT = "Continue what I just played: listen with recent_notes and answer with a phrase."


class Composer:
    def __init__(self, model: Model, studio: Studio) -> None:
        self.model = model
        self.studio = studio
        self.prompts: queue.Queue[str] = queue.Queue()
        self.history: list[ModelMessage] = []
        self.busy = False

    def start(self) -> None:
        threading.Thread(target=self.serve, daemon=True).start()
        threading.Thread(target=self.listen, daemon=True).start()

    def ask(self, prompt: str) -> None:
        self.prompts.put(prompt)

    def respond(self, prompt: str) -> str:
        result = composer.run_sync(
            prompt, model=self.model, deps=self.studio, message_history=self.history
        )
        self.history = result.all_messages()
        return result.output

    def serve(self) -> None:
        while True:
            prompt = self.prompts.get()
            self.busy = True
            try:
                print(f"\nagent: {self.respond(prompt)}\n", flush=True)
            except Exception as error:
                print(f"\nagent error: {error}\n", file=sys.stderr, flush=True)
            finally:
                self.busy = False

    def listen(self) -> None:
        """Each line typed in the terminal is a request to the agent."""
        for line in sys.stdin:
            if line.strip():
                self.ask(line.strip())


def start_composer(settings: Settings, height: float) -> Composer | None:
    """The composer, running, or None when no model is configured."""
    if settings.composer.model is None:
        return None
    studio = Studio(settings.harp, settings.composer, height)
    worker = Composer(build_model(settings.composer), studio)
    worker.start()
    return worker
