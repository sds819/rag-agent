"""The country of an address: the networks of China, and what they say."""

from __future__ import annotations

from rag_agent import country


def test_an_address_of_china_is_in_china():
    """The table holds the networks of China, and an address of them is in China."""
    assert country.networks()
    start, _, _ = country.networks()[0].partition("-")
    assert country.country_of(start) == country.CHINA
    assert country.country_of("114.114.114.114") == country.CHINA
    assert country.country_of("223.5.5.5") == country.CHINA


def test_an_address_outside_the_table_is_in_another_country():
    """An address that is not in the table is not in China."""
    assert country.country_of("8.8.8.8") == country.ELSEWHERE
    assert country.country_of("1.1.1.1") == country.ELSEWHERE


def test_an_address_of_this_machine_is_in_no_country():
    """The house does not know the country of a private address, and it does not guess."""
    assert country.country_of("127.0.0.1") == country.UNKNOWN
    assert country.country_of("192.168.1.5") == country.UNKNOWN
    assert country.country_of("10.0.0.1") == country.UNKNOWN


def test_an_address_of_ipv6_is_in_no_country():
    """The addresses of IPv6 are not in the table: their country is not known."""
    assert country.country_of("240e:1234::1") == country.UNKNOWN
    assert country.country_of("::1") == country.UNKNOWN


def test_an_address_that_is_not_an_address_is_in_no_country():
    """Nonsense is not a country."""
    assert country.country_of("") == country.UNKNOWN
    assert country.country_of("not an address") == country.UNKNOWN


def test_the_table_says_where_it_came_from_and_when_it_was_taken():
    """The table is a fact of the house, and it says of what day it is."""
    assert country.SOURCE.startswith("https://")
    assert country.TAKEN


def test_the_ranges_of_the_table_do_not_touch_one_another():
    """The ranges of the registry were merged: the table says so, and it is true."""
    found = country.ranges()
    assert found
    for (start, end), (next_start, _) in zip(found, found[1:], strict=False):
        assert start <= end < next_start
