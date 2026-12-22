# The web page's fonts

`schola-regular.woff2`, `schola-italic.woff2` and `schola-bold.woff2` are the text faces of
the page that `video2sheet serve` shows (`web.py` serves them as `/assets/<name>`).

They are a modified version of **TeX Gyre Schola 2.005** (30 October 2009), by Bogusław
Jackowski and Janusz M. Nowacki for the GUST e-foundry, on behalf of the TeX Users Groups:
copyright 2007–2009. TeX Gyre Schola is based on URW's Century Schoolbook L, and is
distributed under the GUST Font License (`GUST-FONT-LICENSE.txt`, here), an instance of
the LaTeX Project Public License 1.3c (<https://www.latex-project.org/lppl.txt>).
The original fonts: <https://www.gust.org.pl/projects/e-foundry/tex-gyre/schola>, and in
Debian and Ubuntu as `fonts-texgyre`.

What was changed, as the licence asks of a modified version:

- only the regular, italic and bold styles were taken, from `texgyreschola-*.otf`;
- each was cut down to Latin letters (U+0020–U+00FF), dashes, quotation marks and a few
  symbols (`…`, `€`, `−`, `×`, `←`, `→`) and converted to WOFF2 with fontTools;
- they were renamed **V2S Schola** (family, full and PostScript names), so they are not
  mistaken for TeX Gyre Schola itself, and each file's description says what it is.

`music_symbols.json` holds the music symbols drawn on the page (`glyphs.py`): the outlines and
boxes of sixteen symbols (the G clef, the fermata, three notes, a dot and the digits of time
signatures), copied unchanged from **Leipzig**, the font that comes with Verovio 6.4.1. Leipzig was
created by Etienne Darbellay, Jean-François Marti, Laurent Pugin and Klaus Rettinghaus and is
licensed under the SIL Open Font License 1.1 (`LEIPZIG-OFL.txt`, here), as this file is.
