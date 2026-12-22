"""The page's music symbols come from the font Verovio engraves the score with."""

import re
import xml.etree.ElementTree as ET
from fractions import Fraction

import pytest

from video2sheet import glyphs


def boxes(svg: str) -> tuple[float, ...]:
    return tuple(float(n) for n in re.search(r'viewBox="([^"]+)"', svg).group(1).split())


def test_a_symbol_is_inline_svg_sized_by_its_box():
    clef = glyphs.symbol(glyphs.CLEF, 3)
    ET.fromstring(clef)  # well-formed
    left, top, width, height = boxes(clef)
    assert (left, top, width, height) == (-1, -1083, 647, 1738)  # Leipzig's G clef, drawn y downwards
    assert 'height="3em"' in clef and 'aria-hidden="true"' in clef
    assert 'role="img" aria-label="hold"' in glyphs.symbol(glyphs.FERMATA, 1, label="hold")


def test_every_symbol_the_page_can_ask_for_is_there():
    codes = {glyphs.CLEF, glyphs.FERMATA, glyphs.DOT, *glyphs.NOTES.values(), *(f"E08{digit}" for digit in range(10))}
    for code in codes:
        ET.fromstring(f"<svg>{glyphs.path(code)}</svg>")
        assert glyphs.outline(code).startswith("M")


def test_time_signatures_stack_their_numbers():
    for signature in ("3/4", "6/8", "12/8"):
        svg = glyphs.time_signature(signature, 2)
        ET.fromstring(svg)
        assert f'aria-label="{signature}"' in svg
        top, bottom = signature.split("/")
        assert svg.count("<path") == len(top) + len(bottom)
        assert boxes(svg)[1] < -2 * glyphs.SPACE and boxes(svg)[3] > 4 * glyphs.SPACE  # two staff spaces each
    assert boxes(glyphs.time_signature("12/8", 2))[2] > boxes(glyphs.time_signature("6/8", 2))[2]


@pytest.mark.parametrize(("beat", "label", "paths"), [
    (Fraction(1), "quarter note", 1), (Fraction(3, 2), "dotted quarter note", 2), (Fraction(2), "half note", 1),
    (Fraction(1, 2), "eighth note", 1), (Fraction(3), "dotted half note", 2),
])
def test_the_beat_note_of_a_tempo_mark(beat, label, paths):
    assert glyphs.known_beat(beat)
    svg = glyphs.beat_note(beat, 1.4)
    ET.fromstring(svg)
    assert f'aria-label="{label}"' in svg and svg.count("<path") == paths


def test_a_beat_without_a_note_is_known_as_such():
    assert not glyphs.known_beat(Fraction(5, 4))


def test_a_staff_has_five_lines_and_its_symbols():
    body, box = glyphs.staff((glyphs.CLEF, "3/4"), lines="#123456", ink="#654321", faint=0.5)
    ET.fromstring(f'<svg xmlns="http://www.w3.org/2000/svg">{body}</svg>')
    assert body.count("<rect") == 5 and body.count("<path") == 3
    assert 'fill="#123456" fill-opacity="0.5"' in body and 'fill="#654321"' in body
    assert box[1] < -4 * glyphs.SPACE and box[1] + box[3] > glyphs.SPACE  # the clef fits above and below
    assert glyphs.staff(width=5000)[1][2] == 5000


def test_an_unknown_symbol_says_so():
    with pytest.raises((ValueError, OSError)):
        glyphs.outline("E000-not-there")
