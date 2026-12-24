from datetime import date, time
from typing import Literal

Room = Literal["kitchen", "bedroom", "hall"]


def set_light(room: Room, on: bool, brightness: int | None = None):
    """Switch a light on or off, or dim it to a percentage."""


def play(music: str, volume: int | None = None):
    """Play an artist, a song or a genre."""


def remind(what: str, at: time, day: date | None = None):
    """Remind me of something at a time of day."""
