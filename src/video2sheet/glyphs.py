"""Music symbols for the web page, from the Leipzig font that Verovio engraves the score with.

Verovio ships each symbol's outline (`data/Leipzig/<code>.xml`: a path in font units, y
upwards, 250 units to a staff space) and every symbol's box (`data/Leipzig.xml`). The page
draws them as inline SVG, so its clef, time signatures and tempo marks match the score's and
no music font is sent. The codes are SMuFL's (https://w3c.github.io/smufl/).
"""

from __future__ import annotations

import functools
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

CLEF = "E050"  # G clef: its curl sits on the G line, y = 0
FERMATA = "E4C0"
DOT = "E1E7"
NOTES = {Fraction(2): "E1D3", Fraction(1): "E1D5", Fraction(1, 2): "E1D7"}  # beat in quarters -> note, stem up
SPACE = 250  # a staff space, in font units
_NS = 'xmlns="http://www.w3.org/2000/svg"'


@functools.cache
def _data() -> Path:
    import verovio

    return Path(verovio.__file__).parent / "data"


@functools.cache
def _boxes() -> dict[str, tuple[float, float, float, float, float]]:
    """Each symbol's box: left, bottom, width, height (y upwards) and how far the next one starts."""
    root = ET.parse(_data() / "Leipzig.xml").getroot()
    return {
        g.get("c"): tuple(float(g.get(name)) for name in ("x", "y", "w", "h", "h-a-x"))
        for g in root.iter("g") if g.get("c")
    }


@functools.cache
def outline(code: str) -> str:
    """A symbol's outline (SVG path data, y upwards as in the font)."""
    path = ET.parse(_data() / "Leipzig" / f"{code}.xml").getroot().find("path")
    if path is None or not path.get("d"):
        raise ValueError(f"Verovio has no outline for the music symbol {code}.")
    return path.get("d")


def path(code: str, x: float = 0, y: float = 0) -> str:
    """A symbol drawn with its origin at (x, y) in SVG units (y downwards)."""
    return f'<path transform="translate({x:g} {y:g}) scale(1,-1)" d="{outline(code)}"/>'


def svg(body: str, box: tuple[float, float, float, float], height: float, label: str = "",
        css: str = "glyph") -> str:
    """Inline SVG `height` em tall; `label` names it for screen readers, else they skip it."""
    left, top, width, tall = box
    named = f' role="img" aria-label="{label}"' if label else ' aria-hidden="true"'
    return (f'<svg {_NS} class="{css}" viewBox="{left:g} {top:g} {width:g} {tall:g}" '
            f'width="{height * width / tall:.3g}em" height="{height:g}em" focusable="false"{named}>{body}</svg>')


def symbol(code: str, height: float, label: str = "", css: str = "glyph") -> str:
    left, bottom, width, tall, _ = _boxes()[code]
    return svg(path(code), (left, -(bottom + tall), width, tall), height, label, css)


def _digits(number: str, y: float) -> tuple[str, float]:
    """A row of time-signature digits from x = 0, centred on y; and its width."""
    parts, x = [], 0.0
    for digit in number:
        code = f"E08{digit}"
        parts.append(path(code, x, y))
        x += _boxes()[code][4]
    return "".join(parts), x


def time_signature(signature: str, height: float, css: str = "glyph") -> str:
    """A time signature as engraved: the two numbers stacked, filling two staff spaces each."""
    top, bottom = signature.split("/")
    upper, upper_width = _digits(top, -SPACE)
    lower, lower_width = _digits(bottom, SPACE)
    width = max(upper_width, lower_width)
    body = (f'<g transform="translate({(width - upper_width) / 2:g} 0)">{upper}</g>'
            f'<g transform="translate({(width - lower_width) / 2:g} 0)">{lower}</g>')
    return svg(body, (0, -2 * SPACE - 6, width, 4 * SPACE + 12), height, signature, css)


def beat_note(beat_quarters: Fraction, height: float, css: str = "glyph") -> str:
    """The note a metronome mark counts in: a quarter, a dotted quarter (6/8), a half (2/2)..."""
    dotted = beat_quarters not in NOTES and beat_quarters * 2 / 3 in NOTES
    code = NOTES[beat_quarters * 2 / 3 if dotted else beat_quarters]
    left, bottom, width, tall, advance = _boxes()[code]
    body = path(code)
    if dotted:
        body += path(DOT, advance + 70, 0)
        width = advance + 70 + _boxes()[DOT][2]
    names = {Fraction(2): "half note", Fraction(1): "quarter note", Fraction(1, 2): "eighth note"}
    label = ("dotted " if dotted else "") + names[beat_quarters * 2 / 3 if dotted else beat_quarters]
    return svg(body, (left, -(bottom + tall), width, tall), height, label, css)


def known_beat(beat_quarters: Fraction) -> bool:
    return beat_quarters in NOTES or beat_quarters * 2 / 3 in NOTES


def staff(codes: tuple[str, ...] = (CLEF,), width: float | None = None, lines: str = "currentColor",
          ink: str = "currentColor", faint: float = 1.0) -> tuple[str, tuple[float, float, float, float]]:
    """The start of a staff: five lines with symbols on them (the clef first), as SVG body and box.

    Symbols are placed a staff space apart from x = one space; time-signature digits are
    given as a "3/4" string."""
    parts, x = [], SPACE * 0.6
    for code in codes:
        if "/" in code:
            top, bottom = code.split("/")
            upper, upper_width = _digits(top, -2 * SPACE)  # the upper half of the staff, B line to F line
            lower, lower_width = _digits(bottom, 0)  # the lower half, E line to B line
            body_width = max(upper_width, lower_width)
            parts.append(f'<g transform="translate({x + (body_width - upper_width) / 2:g} 0)">{upper}</g>'
                         f'<g transform="translate({x + (body_width - lower_width) / 2:g} 0)">{lower}</g>')
            x += body_width + SPACE * 0.8
        else:
            parts.append(path(code, x, 0))
            x += _boxes()[code][4] + SPACE * 0.8
    width = width or x
    rules = "".join(f'<rect x="0" y="{SPACE * (1 - line) - 6:g}" width="{width:g}" height="12"/>' for line in range(5))
    top, bottom = -1100, 680  # the G clef reaches 1.3 staff spaces above the top line, 1.6 below the bottom one
    body = f'<g fill="{lines}" fill-opacity="{faint:g}">{rules}</g><g fill="{ink}">{"".join(parts)}</g>'
    return body, (0, top, width, bottom - top)
