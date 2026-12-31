"""The country of an address: the networks of China, and what they say.

The page of the agent is served to the world, and the words of the page
follow the reader: the address of the reader says which country it is in,
and the country says which language the page speaks. The house holds the
networks of China and asks nothing of the network — the table is read
here, so the address of a reader never leaves the machine.

The table is a file of its own (`data/cn-nets.txt`), taken from the
delegated statistics of APNIC (the registry that holds the addresses of
China) on the day the file says, with the ranges of the file merged into
one another. The addresses of IPv6 are not in it: the registry does not
give them out by country, and a reader whose country the house does not
know is a reader whose language the page does not guess.

The table is made by hand, from that file:

    curl -s https://ftp.apnic.net/apnic/stats/apnic/delegated-apnic-extended-latest \
        | grep '|CN|ipv4|'

The lines are the ranges of the registry, and the ranges of the file are
merged into one another before they are written into the file of the
house. The day the file says is the day the registry published its file
on.
"""

from __future__ import annotations

import ipaddress
from bisect import bisect_right
from functools import cache
from importlib.resources import files

CHINA = "cn"
"""The country of the reader: China."""

ELSEWHERE = "elsewhere"
"""The country of the reader: another country."""

UNKNOWN = "unknown"
"""The country of the reader: the house does not know it."""

TAKEN = "2027-01-01"
"""The day the table was taken from the registry."""

SOURCE = "https://ftp.apnic.net/apnic/stats/apnic/delegated-apnic-extended-latest"
"""Where the table comes from: the delegated statistics of the registry."""

FILE = "cn-nets.txt"
"""The name of the file of the table: it travels with the package."""


@cache
def networks() -> tuple[str, ...]:
    """The networks of the table: a range of addresses, from and to."""
    text = files("rag_agent").joinpath("data").joinpath(FILE).read_text(encoding="utf-8")
    return tuple(line.strip() for line in text.split("\n") if line.strip() and not line.startswith("#"))


@cache
def ranges() -> tuple[tuple[int, int], ...]:
    """The networks of the table, as the numbers of the addresses they hold."""
    found: list[tuple[int, int]] = []
    for one in networks():
        start, _, end = one.partition("-")
        first = _number(start)
        last = _number(end)
        if first >= 0 and last >= first:
            found.append((first, last))
    return tuple(found)


@cache
def _starts() -> tuple[int, ...]:
    """The first address of every range: the table is asked by the address."""
    return tuple(start for start, _ in ranges())


def _number(address: str) -> int:
    """The number of an address: four parts, and the first one weighs the most.

    The table holds thousands of ranges and the number of an address is
    asked of it often, so the address is turned into its number here and
    not by the library of the addresses — the library is for the address
    of the reader, which comes once.
    """
    parts = str(address).split(".")
    if len(parts) != 4:
        return -1
    number = 0
    for part in parts:
        piece = part.strip()
        if not piece.isdigit():
            return -1
        number = (number << 8) + int(piece)
    return number


def country_of(address: str) -> str:
    """The country of an address: China, another country, or unknown.

    The address of a reader who is on this machine, or in a network of its
    own, is in no country: the house does not know it and does not guess.
    """
    text = str(address or "").strip()
    if not text:
        return UNKNOWN
    try:
        parsed = ipaddress.ip_address(text)
    except ValueError:
        return UNKNOWN
    if parsed.version != 4:
        """The addresses of IPv6 are not in the table: their country is not known."""
        return UNKNOWN
    if parsed.is_private or parsed.is_loopback or parsed.is_reserved:
        """A reader of this machine is not a reader of a country."""
        return UNKNOWN
    number = int(parsed)
    found = ranges()
    place = bisect_right(_starts(), number) - 1
    if place >= 0 and number <= found[place][1]:
        return CHINA
    return ELSEWHERE
