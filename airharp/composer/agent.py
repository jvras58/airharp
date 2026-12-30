"""The composer agent: a Pydantic AI agent that listens to the harp and writes music for it.

It works with any OpenAI-compatible API. The model is chosen at run time, so tests can swap
in a scripted one. Pydantic AI's startup banner is off, since it would clutter the terminal;
its daily update check only ever starts from the banner, so it is off too.
"""

import time

import pydantic_ai
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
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
- play_phrase: play a melody for the player to hear. Strings for its notes that are not on
  screen yet appear by themselves, so the player can play it back.
- place_strings: put strings on screen for chosen notes without playing them. Set replace only
  when the player asks to start over, since it removes the strings they made.

When the player asks you to create, compose or continue something, play it with play_phrase.

Your reply is shown inside the camera window, which only renders plain text: no markdown, no
emoji. Keep it to one or two short sentences, in the player's language (Brazilian Portuguese
unless they write in another one), and name the notes you used.
"""

pydantic_ai.BANNER_ENABLED = False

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


def build_settings(settings: ComposerSettings) -> OpenAIChatModelSettings:
    """Only the options that are set, since not every server accepts each of them."""
    model_settings = OpenAIChatModelSettings()
    if settings.max_tokens is not None:
        model_settings["max_tokens"] = settings.max_tokens
    if settings.reasoning_effort is not None:
        model_settings["openai_reasoning_effort"] = settings.reasoning_effort
    return model_settings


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
    return f"playing {len(phrase.notes)} notes over {phrase.seconds:.1f} s"


@composer.tool
def place_strings(ctx: RunContext[Studio], layout: StringLayout) -> str:
    """Put strings on screen, one per note, sized so each plays its note."""
    check_notes(ctx.deps, layout.notes)
    ctx.deps.commands.put(layout)
    return f"placed {len(layout.notes)} strings"
