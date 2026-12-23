"""Days the way people say them.

Small models are bad at calendars and computers are not, so the model never works out a date. It
writes ``+1`` for tomorrow, ``friday`` or ``03-31``, and `resolve` looks at the calendar.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
FARTHEST = 366  # days ahead that can be written as +N
YEARS = range(2000, 2100)


def is_date(value: str) -> bool:
    try:
        resolve(value, date(2027, 1, 1))
    except ValueError:
        return False
    return True


def resolve(value: str, today: date) -> date:
    """``+2`` is in two days, ``friday`` the next Friday, ``03-31`` the next 31 March."""
    if re.fullmatch(r"\+(0|[1-9]\d{0,2})", value) and int(value) <= FARTHEST:
        return today + timedelta(days=int(value))
    if value in WEEKDAYS:
        ahead = (WEEKDAYS.index(value) - today.weekday() - 1) % 7 + 1
        return today + timedelta(days=ahead)
    if match := re.fullmatch(r"(\d\d)-(\d\d)", value):
        month, day = int(match[1]), int(match[2])
        for year in range(today.year, today.year + 9):  # 29 February can be eight years away
            try:
                found = date(year, month, day)
            except ValueError:
                continue
            if found >= today:
                return found
    if re.fullmatch(r"\d{4}-\d\d-\d\d", value) and int(value[:4]) in YEARS:
        return date.fromisoformat(value)
    raise ValueError(f"{value!r} is not a date")


def days_of_the_year(year: int) -> list[str]:
    """``01-01`` to ``12-31``, with ``02-29`` if the year has one."""
    first = date(year, 1, 1)
    count = (date(year + 1, 1, 1) - first).days
    return [f"{first + timedelta(days=n):%m-%d}" for n in range(count)]
