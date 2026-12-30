"""Composer agent: note naming, phrases, the studio queue and tool calls with a scripted model."""

import numpy as np
import pydantic_ai
import pytest
from conftest import make_hand
from pydantic_ai import ModelMessage, ModelResponse, TextPart, ToolCallPart, models
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from airharp.composer.agent import build_model, build_settings
from airharp.composer.phrase import Phrase, PhraseNote, StringLayout
from airharp.composer.studio import Studio
from airharp.composer.talk import TalkBox
from airharp.composer.worker import (
    CONTINUE_LABEL,
    CONTINUE_PROMPT,
    MEMORY_RUNS,
    REPLY_SECONDS,
    THINKING,
    Composer,
)
from airharp.config.settings import ComposerSettings
from airharp.graphics.overlay import PANEL_WIDTH, TALK_LINES, draw_talk, plain
from airharp.graphics.scene import Scene
from airharp.instrument.harp import Harp
from airharp.instrument.scale import length_for_note, note_for_length, note_frequency, note_name

models.ALLOW_MODEL_REQUESTS = False


@pytest.fixture
def studio(settings) -> Studio:
    return Studio(settings.harp, settings.composer, height=720)


def scripted(*responses: ModelResponse) -> FunctionModel:
    """A model that answers each request with the next canned response."""
    queue = list(responses)

    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return queue.pop(0)

    return FunctionModel(answer)


def phrase_call(*notes: int) -> ToolCallPart:
    steps = [{"note": note, "beats": 1} for note in notes]
    return ToolCallPart("play_phrase", {"phrase": {"tempo": 120, "notes": steps}})


def test_note_names_follow_the_scale(settings):
    names = [note_name(note_frequency(note, settings.harp)) for note in (0, 1, 2, 3, 4, 5, 23)]
    assert names == ["C2", "D2", "Eb2", "G2", "Ab2", "C3", "G6"]


def test_length_for_note_round_trips(settings):
    for note in range(settings.harp.note_count):
        assert (
            note_for_length(length_for_note(note, 1280, settings.harp), 1280, settings.harp) == note
        )


def test_phrase_timeline_follows_tempo():
    phrase = Phrase(tempo=120, notes=[PhraseNote(note=3, beats=1), PhraseNote(note=5, beats=0.5)])
    assert phrase.timeline(10.0) == [(10.0, 3), (10.5, 5)]


def test_studio_plays_queued_phrases_on_time(studio, settings):
    harp = Harp(settings.harp, longest=1280)
    studio.commands.put(Phrase(tempo=60, notes=[PhraseNote(note=3, beats=1)] * 2))
    assert studio.step(harp, 0.0) == [3]
    assert studio.step(harp, 0.5) == []
    assert studio.step(harp, 1.0) == [3]


def test_phrase_puts_up_strings_for_notes_missing_on_screen(studio, settings):
    harp = Harp(settings.harp, longest=1280)
    studio.commands.put(StringLayout(notes=[5], replace=False))
    studio.commands.put(
        Phrase(tempo=120, notes=[PhraseNote(note=n, beats=1) for n in (5, 7, 5, 9)])
    )
    studio.step(harp, 0.0)
    assert sorted(string.note for string in harp.strings) == [5, 7, 9]
    assert next(s for s in harp.strings if s.note == 5).plucked_at == 0.0


def test_phrases_play_one_after_another(studio, settings):
    harp = Harp(settings.harp, longest=1280)
    studio.commands.put(Phrase(tempo=60, notes=[PhraseNote(note=3, beats=1)] * 2))
    studio.commands.put(Phrase(tempo=60, notes=[PhraseNote(note=7, beats=1)]))
    assert [studio.step(harp, t) for t in (0.0, 1.0, 2.0)] == [[3], [3], [7]]
    studio.commands.put(Phrase(tempo=60, notes=[PhraseNote(note=9, beats=4)] * 2))
    studio.step(harp, 3.0)
    studio.stop()
    assert studio.step(harp, 10.0) == []
    studio.commands.put(Phrase(tempo=60, notes=[PhraseNote(note=5, beats=1)]))
    assert studio.step(harp, 10.0) == [5]


def test_agent_strings_never_share_a_row(studio, settings):
    harp = Harp(settings.harp, longest=1280)
    studio.lay_out(harp, StringLayout(notes=[5, 7], replace=False))
    studio.lay_out(harp, StringLayout(notes=[9, 12, 7], replace=False))
    rows = [string.start[1] for string in harp.strings]
    assert sorted(string.note for string in harp.strings) == [5, 7, 9, 12]
    assert len(set(rows)) == len(rows)


def test_studio_lays_out_strings_for_the_notes(studio, settings):
    harp = Harp(settings.harp, longest=1280)
    harp.add_string(np.array([0.0, 0.0]), np.array([500.0, 0.0]))
    studio.commands.put(StringLayout(notes=[10, 0, 23], replace=True))
    studio.step(harp, 0.0)
    assert sorted(string.note for string in harp.strings) == [0, 10, 23]
    assert studio.strings == (23, 10, 0)
    lowest = next(string for string in harp.strings if string.note == 0)
    assert lowest.start[1] > harp.strings[0].start[1]


def test_studio_keeps_the_player_strings_unless_told_to_replace(studio, settings):
    harp = Harp(settings.harp, longest=1280)
    harp.add_string(np.array([0.0, 0.0]), np.array([500.0, 0.0]))
    studio.commands.put(StringLayout(notes=[10], replace=False))
    studio.step(harp, 0.0)
    assert len(harp.strings) == 2


def test_tool_inputs_forbid_extra_fields_in_their_schema():
    schema = Phrase.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["PhraseNote"]["additionalProperties"] is False
    assert StringLayout.model_json_schema()["additionalProperties"] is False
    assert set(schema["required"]) == {"tempo", "notes"}
    assert set(StringLayout.model_json_schema()["required"]) == {"notes", "replace"}


def test_studio_records_what_the_player_plays(studio):
    studio.record(5, 1.0)
    studio.record(8, 2.0)
    recent = studio.recent(3.0)
    assert [(n.name, n.seconds_ago) for n in recent] == [("C3", 2.0), ("G3", 1.0)]


def test_agent_tools_queue_commands_and_keep_history(studio):
    model = scripted(
        ModelResponse(
            parts=[
                ToolCallPart("place_strings", {"layout": {"notes": [5, 7, 10], "replace": False}})
            ]
        ),
        ModelResponse(parts=[phrase_call(5, 7, 10)]),
        ModelResponse(parts=[TextPart("toquei C3, G3 e C4")]),
        ModelResponse(parts=[TextPart("lembro da frase anterior")]),
    )
    composer = Composer(model, studio)
    assert composer.respond("monta e toca algo") == "toquei C3, G3 e C4"
    assert isinstance(studio.commands.get_nowait(), StringLayout)
    assert isinstance(studio.commands.get_nowait(), Phrase)
    turns = len(composer.history)
    composer.respond("e agora?")
    assert len(composer.history) > turns


def test_memory_keeps_only_the_last_requests(studio):
    replies = [ModelResponse(parts=[TextPart(f"r{n}")]) for n in range(MEMORY_RUNS + 1)]
    composer = Composer(scripted(*replies), studio)
    for n in range(MEMORY_RUNS + 1):
        composer.respond(f"p{n}")
    prompts = [p.content for m in composer.history for p in m.parts if p.part_kind == "user-prompt"]
    assert prompts == [f"p{n}" for n in range(1, MEMORY_RUNS + 1)]


def test_notes_outside_the_scale_are_sent_back_to_the_model(studio):
    def answer(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[phrase_call(5, 99)])
        if len(messages) == 3:
            return ModelResponse(parts=[phrase_call(5, 9)])
        return ModelResponse(parts=[TextPart("corrigido")])

    composer = Composer(FunctionModel(answer), studio)
    assert composer.respond("toca") == "corrigido"
    queued = studio.commands.get_nowait()
    assert [step.note for step in queued.notes] == [5, 9]
    assert studio.commands.empty()


def test_model_points_at_any_openai_compatible_server():
    model = build_model(ComposerSettings(model="llama3.1", base_url="http://localhost:11434/v1"))
    assert model.model_name == "llama3.1"
    assert isinstance(model._provider, OpenAICompatibleProvider)
    with pytest.raises(ValueError, match="AIRHARP_COMPOSER__MODEL"):
        build_model(ComposerSettings())


def test_menu_shows_the_agent_only_when_configured(settings):
    scene = Scene(settings.particles, settings.display)
    harp = Harp(settings.harp, longest=1280)
    assert "a" not in {key for key, _, _ in scene.menu(harp)}
    scene.agent_enabled, scene.agent_busy = True, True
    scene.talk = "toca algo"
    assert {("t", "talk", True), ("a", "agent", True)} <= set(scene.menu(harp))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    scene.draw(frame, [make_hand("Right", (500, 500), False)], harp, 0.0)
    assert frame.any()


def test_talk_box_types_and_sends_a_request():
    talk = TalkBox()
    assert talk.key(ord("x")) is None
    talk.start()
    for code in (*b"tocx", 0xFF08, *b"a ", 0xE1, ord("!")):
        assert talk.key(code) is None
    assert talk.text == "toca \xe1!"
    assert talk.key(0xFF0D) == "toca \xe1!"
    assert not talk.open
    talk.start()
    talk.key(ord("a"))
    talk.key(27)
    assert not talk.open


def test_talk_box_ignores_an_empty_request():
    talk = TalkBox()
    talk.start()
    talk.key(ord(" "))
    assert talk.key(13) is None
    assert not talk.open


def test_caption_shows_thinking_then_the_reply_for_a_while(studio):
    composer = Composer(scripted(), studio)
    assert composer.caption(0.0) == ""
    composer.busy, composer.label = True, "toca"
    assert composer.caption(0.0) == f"{THINKING}     toca"
    assert composer.caption(1.0) == f"{THINKING}..   toca"
    composer.busy, composer.reply, composer.replied_at = False, "toquei C3", 10.0
    assert composer.caption(12.0) == "toquei C3"
    assert composer.caption(10.0 + REPLY_SECONDS + 1) == ""


def test_composer_takes_one_request_at_a_time(studio):
    composer = Composer(scripted(), studio)
    assert composer.ready
    composer.ask("toca")
    assert not composer.ready
    composer.prompts.get_nowait()
    composer.busy = True
    assert not composer.ready


def test_talk_box_keeps_clear_of_the_panel_and_the_top(settings):
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:] = 200
    draw_talk(frame, None, "uma resposta bem longa " * 200, True)
    darkened = np.flatnonzero((frame[:, :, 0] < 100).any(axis=1))
    assert frame[:, 1280 - PANEL_WIDTH - 10 :].min() == 200
    assert darkened.min() > 720 - 56 - 20 - TALK_LINES * 24 - 20


def test_continue_request_shows_a_short_label(studio):
    composer = Composer(scripted(ModelResponse(parts=[TextPart("ok")])), studio)
    composer.ask(CONTINUE_PROMPT, CONTINUE_LABEL)
    assert composer.prompts.get_nowait() == (CONTINUE_PROMPT, CONTINUE_LABEL)
    composer.ask("toca")
    assert composer.prompts.get_nowait() == ("toca", "toca")


def test_only_the_options_that_are_set_are_sent():
    assert build_settings(ComposerSettings()) == {}
    settings = build_settings(ComposerSettings(max_tokens=4096, reasoning_effort="high"))
    assert settings == {"max_tokens": 4096, "openai_reasoning_effort": "high"}


def test_pydantic_ai_banner_is_off():
    assert pydantic_ai.BANNER_ENABLED is False


def test_talk_box_draws_accented_text_without_breaking():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    draw_talk(frame, "melodia alegre", "Toquei Dó, Ré e Mi bemol, terminando em Dó. " * 5, False)
    assert plain("Dó ré ção") == "Do re cao"
    assert frame.any()
