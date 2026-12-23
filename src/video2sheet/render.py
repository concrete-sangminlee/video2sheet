"""Engrave MusicXML into pages: SVG with Verovio, then PNG and PDF."""

from __future__ import annotations

import io
import re
import unicodedata
from importlib import resources
from pathlib import Path

# A4 at Verovio's unit of a tenth of a millimetre.
_PAGE_WIDTH, _PAGE_HEIGHT = 2100, 2970
_PHONE_WIDTH = 1200  # the same music on lines a phone held upright can show large enough to read
_TITLE_WIDTH = 18600  # what a title may take of the 19000 units between the margins


_HEADER = re.compile(r'<g [^>]*class="pgHead[^"]*">.*?</g>', re.DOTALL)
# Verovio draws the note in a tempo mark with its music font, embedded in the SVG as a web
# font. The rasterizer cannot use embedded fonts, so for PNG and PDF the note becomes the
# plain Unicode sign.
_TEMPO_GLYPHS = {"\ueca5": "\u2669", "\ueca7": "\u266a", "\ueca3": "\U0001d15e", "\uecb7": "."}
_MUSIC_TEXT = re.compile(r'<tspan font-family="[^"]*" font-size="(\d+)px">([^<]*)</tspan>')
_XML_DECLARATION = re.compile(r"<\?xml[^>]*\?>")
_BAR_NUMBER = re.compile(
    r'<g [^>]*class="mNum[^"]*">\s*<text[^>]*>\s*<tspan[^>]*>\s*<tspan[^>]*>(\d+)</tspan>\s*</tspan>\s*</text>\s*</g>'
)


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _width(text: str) -> float:
    """About how wide a line of text is, in units of its font size."""
    return sum(1.0 if unicodedata.east_asian_width(c) in "WF" else 0.62 if c.isupper() else 0.5 for c in text)


def _cut(text: str, width: float) -> str:
    """The text, or as much of it as fits with an ellipsis after it."""
    if _width(text) <= width:
        return text
    while text and _width(text) > width - 1:
        text = text[:-1]
    return text.rstrip() + "\u2026"


def _title_lines(title: str) -> tuple[list[str], int]:
    """A title in lines that fit across the page, and their size: a video's title is often long,
    so it is set smaller, then on two lines, and only what still does not fit is cut."""
    title = " ".join(title.split())
    size = min(600, int(_TITLE_WIDTH / max(1.0, _width(title))))
    if size >= 430:
        return [title], size
    size = 430
    words, first = title.split(" "), ""
    while words and _width(f"{first} {words[0]}".strip()) * size <= _TITLE_WIDTH:
        first = f"{first} {words.pop(0)}".strip()
    if not first:  # one long word, as in Japanese or Chinese: break it anywhere
        while _width(first + title[len(first)]) * size <= _TITLE_WIDTH:
            first += title[len(first)]
        words = [title[len(first):]]
    return [first, _cut(" ".join(words), _TITLE_WIDTH / size)], size


def _header(title: str, subtitle: str) -> str:
    """Title centred, subtitle under it on the right, in Verovio's page coordinates."""
    titles, size = _title_lines(title)
    subtitle = _cut(subtitle, _TITLE_WIDTH / 290)
    first = 430
    lines = [
        f'<text x="9500" y="{first + 480 * row}" text-anchor="middle" font-size="{size}px">{_escape(line)}</text>'
        for row, line in enumerate(titles)
    ]
    if subtitle.strip():
        lines.append(
            f'<text x="19000" y="{first + 480 * len(titles) - 10}" text-anchor="end" '
            'font-size="290px" font-style="italic">'
            f"{_escape(subtitle)}</text>"
        )
    return '<g class="pgHead">' + "".join(lines) + "</g>"


def render_svg(musicxml: str | Path, title: str = "", subtitle: str = "", scale: int = 40,
               phone: bool = False) -> list[str]:
    """Engrave a MusicXML file. Returns one SVG document per page. With `phone`, on one narrow
    page as long as the music, without the title."""
    import verovio

    toolkit = verovio.toolkit()
    # Verovio keeps its font folder per thread and sets it only in the thread that imported
    # it; anywhere else (the web page's job thread) it would look in a folder that does not
    # exist, and the fonts of other threads can go missing too.
    toolkit.setResourcePath(str(resources.files("verovio") / "data"))
    toolkit.setOptions(
        {
            "pageWidth": _PHONE_WIDTH if phone else _PAGE_WIDTH,
            "pageHeight": 60000 if phone else _PAGE_HEIGHT,
            "adjustPageHeight": phone,
            "scale": scale,
            "pageMarginTop": 100,
            "pageMarginBottom": 100,
            "pageMarginLeft": 40 if phone else 100,
            "pageMarginRight": 40 if phone else 100,
            "footer": "none",
            "header": "none" if phone else "auto",
            "bottomMarginHeader": 9.0 if len(_title_lines(title)[0]) > 1 else 5.0,  # room for _header's lines
            "breaks": "auto",
            "mnumInterval": 1,  # number every bar, so a bar can be referred to
            "svgViewBox": True,
        }
    )
    data = Path(musicxml).read_text(encoding="utf-8") if isinstance(musicxml, Path) else musicxml
    if not toolkit.loadData(data):
        raise ValueError("The engraver could not read this MusicXML.")
    pages = [toolkit.renderToSVG(page) for page in range(1, toolkit.getPageCount() + 1)]
    if pages and title:
        pages[0] = _HEADER.sub(lambda _: _header(title, subtitle), pages[0], count=1)
    if pages and any(match.group(1) == "0" for match in _BAR_NUMBER.finditer(pages[0])):
        # A pickup bar has no number, and the tempo mark above it runs into the number of bar 1.
        pages[0] = _BAR_NUMBER.sub(lambda m: "" if m.group(1) in ("0", "1") else m.group(0), pages[0])
    return pages


def svg_to_png(svg: str, width: int = 1240) -> bytes:
    """Rasterize one page on a white background."""
    import resvg_py

    def plain(match: re.Match) -> str:
        text = match.group(2)
        if not any(glyph in text for glyph in _TEMPO_GLYPHS):
            return match.group(0)
        for glyph, sign in _TEMPO_GLYPHS.items():
            text = text.replace(glyph, sign)
        size = int(match.group(1)) * 9 // 16
        note, dot, _ = text.replace(" ", "").partition(".")
        dot = f'<tspan dx="-{size // 4}">.</tspan>' if dot else ""  # tuck the dot of a dotted note against it
        return f'<tspan font-size="{size}px">{note}{dot}</tspan>'

    svg = _MUSIC_TEXT.sub(plain, svg)
    return bytes(resvg_py.svg_to_bytes(svg_string=svg, width=width, background="#ffffff"))


def write_pages(svgs: list[str], directory: Path, stem: str = "page", width: int = 1240) -> list[Path]:
    """Save every page as SVG and PNG. Returns the PNG paths."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for number, svg in enumerate(svgs, start=1):
        (directory / f"{stem}-{number}.svg").write_text(svg, encoding="utf-8")
        png = directory / f"{stem}-{number}.png"
        png.write_bytes(svg_to_png(svg, width))
        paths.append(png)
    return paths


def write_pdf(svgs: list[str], path: Path, dpi: int = 200) -> Path:
    """Save all pages as one PDF (pages are images at the given resolution)."""
    from PIL import Image

    width = round(_PAGE_WIDTH / 254 * dpi)
    pages = [Image.open(io.BytesIO(svg_to_png(svg, width))).convert("RGB") for svg in svgs]
    if not pages:
        raise ValueError("Nothing to write: the score has no pages.")
    pages[0].save(str(path), "PDF", resolution=float(dpi), save_all=True, append_images=pages[1:])
    return path


def write_html(svgs: list[str], path: Path, title: str, phone: list[str] = ()) -> Path:
    """Save a single self-contained web page showing every page of the score; `phone` is the
    same score on narrow pages, shown instead on a narrow screen."""
    safe_title = _escape(title)
    body = "\n".join(
        f'<section class="page{kind}">{_XML_DECLARATION.sub("", svg)}</section>'
        for kind, pages in ((" wide" if phone else "", svgs), (" narrow", phone)) for svg in pages
    )
    path.write_text(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>{safe_title}</title>"
        # The pages lie on the web page's green, as the score does there (web.py).
        "<style>body{margin:0;background:#173a31;font-family:system-ui,sans-serif}"
        ".page{background:#fbfaf6;max-width:900px;margin:20px auto;box-shadow:0 2px 3px rgba(0,0,0,.3),"
        "0 26px 44px -26px rgba(0,0,0,.75)}"
        ".page svg{display:block;width:100%;height:auto}"
        ".narrow{display:none}@media screen and (max-width:600px){.wide{display:none}.narrow{display:block;margin:0}}"
        "@media print{body{background:#fff}.page{box-shadow:none;margin:0;max-width:none;page-break-after:always}}"
        f"</style></head><body>\n{body}\n</body></html>\n",
        encoding="utf-8",
    )
    return path
