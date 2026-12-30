"""The composer agent: a Pydantic AI agent that listens to the harp and writes music for it.

It works with any OpenAI-compatible API. The model is chosen at run time, so tests can swap
in a scripted one. Pydantic AI's startup banner and daily update check are off unless the
environment turns them back on: the banner would clutter the terminal.
"""

import os
import time

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from airharp.composer.phrase import NoteInfo, Phrase, PlayedNote, StringLayout
from airharp.composer.studio import Studio
from airharp.config.settings import ComposerSettings

INSTRUCTIONS = """\
You are a composing partner inside an air harp. The player stretches strings in the air with
their hands and plucks them; you help them write music for it.

Every note is an index into the harp's scale, listed below with its name. Use only those
indexes. Phrases sound best when they move mostly by step, repeat and vary short motifs, and
end on a C.

Tools:
- recent_notes: what the player just played. Call it before answering or continuing them.
- harp_strings: the strings on screen right now.
- play_phrase: play a melody for the player to hear.
- place_strings: put strings on screen for chosen notes, so the player can play them by hand.

When the player asks you to create or compose something, place strings for its notes and play
it, so they can hear it and then play it themselves. When they ask you to continue or answer
what they played, only play a phrase. Set replace only when they ask to start over, since it
removes the strings they made.

Your reply is shown inside the camera window, which only renders plain text: no markdown, no
emoji. Keep it to one or two short sentences, in the player's language (Brazilian Portuguese
unless they write in another one), and name the notes you used.
"""

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")

composer = Agent(deps_type=Studio, output_type=str, instructions=INSTRUCTIONS)


def build_model(settings: ComposerSettings) -> OpenAIChatModel:
    """OpenAI itself when base_url is empty, otherwise any OpenAI-compatible server."""
    if settings.model is None:
        raise ValueError("set AIRHARP_COMPOSER__MODEL to use the composer")
    api_key = settings.api_key.get_secret_value() if settings.api_key else None
    if settings.base_url is None:
        provider = OpenAIProvider(api_key=api_key)
    else:
        provider = OpenAICompatibleProvider("airharp", base_url=settings.base_url, api_key=api_key)
    return OpenAIChatModel(settings.model, provider=provider)


def check_notes(studio: Studio, notes: list[int]) -> None:
    """Send bad input back to the model to fix, instead of failing the run."""
    count = studio.harp_settings.note_count
    wrong = sorted({note for note in notes if not 0 <= note < count})
    if wrong:
        raise ModelRetry(f"notes {wrong} are outside the scale; use indexes 0 to {count - 1}")
    limit = studio.composer_settings.max_phrase_notes
    if len(notes) > limit:
        raise ModelRetry(f"use at most {limit} notes")


@composer.instructions
def scale(ctx: RunContext[Studio]) -> str:
    notes = (ctx.deps.info(note) for note in range(ctx.deps.harp_settings.note_count))
    return "Scale: " + ", ".join(f"{info.note}={info.name}" for info in notes)


@composer.tool
def recent_notes(ctx: RunContext[Studio]) -> list[PlayedNote]:
    """Notes the player plucked recently, oldest first."""
    return ctx.deps.recent(time.monotonic())


@composer.tool
def harp_strings(ctx: RunContext[Studio]) -> list[NoteInfo]:
    """Notes of the strings on screen right now."""
    return [ctx.deps.info(note) for note in ctx.deps.strings]


@composer.tool
def play_phrase(ctx: RunContext[Studio], phrase: Phrase) -> str:
    """Play a melody through the harp's synthesizer."""
    check_notes(ctx.deps, [step.note for step in phrase.notes])
    ctx.deps.commands.put(phrase)
    seconds = sum(step.beats for step in phrase.notes) * 60 / phrase.tempo
    return f"playing {len(phrase.notes)} notes over {seconds:.1f} s"


@composer.tool
def place_strings(ctx: RunContext[Studio], layout: StringLayout) -> str:
    """Put strings on screen, one per note, sized so each plays its note."""
    check_notes(ctx.deps, layout.notes)
    ctx.deps.commands.put(layout)
    return f"placed {len(layout.notes)} strings"
