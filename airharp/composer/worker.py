"""Runs the composer agent on a background thread, fed by the talk box and the a key.

The agent remembers the last few requests; older ones are dropped whole, so every request it
sees keeps its tool calls and their results, and free API tiers with a tokens-per-minute limit
are not flooded by a growing history. Replies get room for long reasoning, but max_tokens stays
under the 8000 tokens per minute that Groq's free tier counts it against. The latest reply is
kept for the window to show.
"""

import itertools
import queue
import sys
import threading
import time
from collections import deque

from pydantic_ai import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.models.openai import OpenAIChatModelSettings

from airharp.composer.agent import build_model, composer
from airharp.composer.studio import Studio
from airharp.config.settings import Settings

CONTINUE_PROMPT = "Continue what I just played: listen with recent_notes and answer with a phrase."
CONTINUE_LABEL = "continuing what you played"
REPLY_SECONDS = 15.0
MAX_TOKENS = 4096
MEMORY_RUNS = 4
THINKING = "thinking"


class Composer:
    def __init__(self, model: Model, studio: Studio, reasoning_effort: str | None = None) -> None:
        self.model = model
        self.studio = studio
        self.model_settings = OpenAIChatModelSettings(max_tokens=MAX_TOKENS)
        if reasoning_effort:
            self.model_settings["openai_reasoning_effort"] = reasoning_effort
        self.prompts: queue.Queue[tuple[str, str]] = queue.Queue()
        self.runs: deque[list[ModelMessage]] = deque(maxlen=MEMORY_RUNS)
        self.busy = False
        self.label = ""
        self.reply = ""
        self.replied_at = float("-inf")

    def start(self) -> None:
        threading.Thread(target=self.serve, daemon=True).start()

    @property
    def ready(self) -> bool:
        """Free for a new request; requests are taken one at a time, so a held key cannot queue
        dozens of them and spend a free tier's daily quota."""
        return not self.busy and self.prompts.empty()

    def ask(self, prompt: str, label: str | None = None) -> None:
        """Queue a request; the window shows label while it runs, the prompt itself by default."""
        self.prompts.put((prompt, label or prompt))

    def caption(self, now: float) -> str:
        """What the window shows: what the agent is working on, or its latest reply for a while."""
        if self.busy:
            dots = "." * (int(now * 2) % 4)
            return f"{THINKING}{dots:<3}  {self.label}"
        return self.reply if now - self.replied_at < REPLY_SECONDS else ""

    def respond(self, prompt: str) -> str:
        result = composer.run_sync(
            prompt,
            model=self.model,
            deps=self.studio,
            message_history=self.history,
            model_settings=self.model_settings,
        )
        self.runs.append(result.new_messages())
        return result.output

    @property
    def history(self) -> list[ModelMessage]:
        return list(itertools.chain.from_iterable(self.runs))

    def serve(self) -> None:
        while True:
            prompt, self.label = self.prompts.get()
            self.busy = True
            try:
                reply = self.respond(prompt)
            except Exception as error:
                print(f"agent error: {error}", file=sys.stderr, flush=True)
                reply = f"error: {type(error).__name__}, details in the terminal"
            self.reply, self.replied_at = reply, time.monotonic()
            self.busy = False


def start_composer(settings: Settings, height: float) -> Composer | None:
    """The composer, running, or None when no model is configured."""
    if settings.composer.model is None:
        return None
    studio = Studio(settings.harp, settings.composer, height)
    worker = Composer(build_model(settings.composer), studio, settings.composer.reasoning_effort)
    worker.start()
    return worker
