"""What the composer agent reads and writes: notes by index in the harp's scale, and phrases.

Tool inputs forbid extra fields and have no defaults, so their JSON schemas set
additionalProperties to false and list every field as required, which providers that enforce
strict tool schemas demand.
"""

from pydantic import BaseModel, ConfigDict, Field

STRICT = ConfigDict(extra="forbid")


class NoteInfo(BaseModel):
    note: int
    name: str


class PlayedNote(NoteInfo):
    seconds_ago: float


class PhraseNote(BaseModel):
    model_config = STRICT

    note: int = Field(description="Index into the harp's scale, 0 is the lowest note.")
    beats: float = Field(gt=0, le=8, description="How long until the next note, in beats.")


class Phrase(BaseModel):
    """A melody to play, one note after another at a steady tempo."""

    model_config = STRICT

    tempo: float = Field(ge=30, le=240, description="Beats per minute.")
    notes: list[PhraseNote] = Field(min_length=1)

    @property
    def seconds(self) -> float:
        return sum(step.beats for step in self.notes) * 60 / self.tempo

    def timeline(self, start: float) -> list[tuple[float, int]]:
        """When each note sounds, in seconds on the same clock as start."""
        beat = 60 / self.tempo
        times, now = [], start
        for step in self.notes:
            times.append((now, step.note))
            now += step.beats * beat
        return times


class StringLayout(BaseModel):
    """Strings to put on screen so the player can play these notes by hand."""

    model_config = STRICT

    notes: list[int] = Field(min_length=1)
    replace: bool = Field(description="Remove the player's strings first.")
