"""Eight functions of a smart home. They only print; put your own code behind them."""

from datetime import time
from typing import Annotated, Literal

Room = Literal["kitchen", "living_room", "bedroom", "bathroom", "hall", "office", "everywhere"]
Day = Literal["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
Percent = Annotated[int, range(0, 101)]


def set_light(room: Room, on: bool, brightness: Percent | None = None) -> None:
    """Switch the light in a room on or off, or dim it to a brightness in percent."""
    level = "off" if not on else "on" if brightness is None else f"{brightness}%"
    print(f"light in {room}: {level}")


def set_temperature(room: Room, celsius: float) -> None:
    """Heat or cool a room to a temperature."""
    print(f"heating in {room}: {celsius:g} degrees")


def set_blinds(room: Room, position: Literal["open", "half", "closed"]) -> None:
    """Open or close the blinds or curtains of a room."""
    print(f"blinds in {room}: {position}")


def play(music: str, volume: Percent | None = None) -> None:
    """Play an artist, a song, an album or a genre."""
    print(f"playing {music}" + (f" at volume {volume}" if volume is not None else ""))


def stop_music() -> None:
    """Stop the music."""
    print("music stopped")


def set_alarm(at: time, days: list[Day] | None = None) -> None:
    """Ring at a time of day, once or every week on the given days."""
    print(f"alarm at {at:%H:%M}" + (f" every {', '.join(days)}" if days else ""))


def start_timer(minutes: int, label: str | None = None) -> None:
    """Count down a number of minutes."""
    print(f"timer: {minutes} min" + (f" for {label}" if label else ""))


def add_to_shopping_list(items: list[str]) -> None:
    """Put things on the shopping list."""
    print(f"to buy: {', '.join(items)}")
