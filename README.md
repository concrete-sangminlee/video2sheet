# video2sheet

Turn a music video into sheet music. Give it a YouTube link (or an audio file) and
it writes a score for piano, for violin, or of the melody alone, as PDF, MusicXML and MIDI,
and plays the score back so it can be checked by ear: a violin part on a violin that sounds
bowed, with vibrato, phrasing and a room around it.

![Greensleeves, transcribed from a recording](docs/example-greensleeves.png)

*Transcribed by `video2sheet quick` from a piano recording; nothing was edited by hand.*

There are two ways to run it:

- **`video2sheet make`** hands the job to a Claude agent. It reads the video's title and
  description, picks the note model, compares several readings of the rhythm, looks at
  the engraved pages, tries again where they look wrong, and tells you how far to trust
  the result. Needs a Claude API account.
- **`video2sheet quick`** does one pass with the best automatic guess. Free, offline
  once the audio is on disk, and you correct it yourself with `--time`, `--bpm`, `--key`.

Either can also run as a **web page behind a password** (`video2sheet serve`) that works
on a phone: paste a YouTube link, get the score. See [The web page](#the-web-page).

> **Status:** `quick` is measured on the benchmark below. `make` is complete and tested
> against a scripted copy of the Claude API, but has not yet been run against the real
> service, and no real YouTube download has been tried (see the notes on each below).

## What to expect

It works best on **solo piano**.

**Rhythm in real performances.** Players slow down, push ahead and pause, so the beat
is followed through the music rather than fitted with one tempo. Measured on 210
recorded piano performances that were not used to build it (MAESTRO, with beats and
bar lines annotated by hand in ASAP), from the notes as played:

| | Beats found | Pulse found | Bar lines found |
| --- | --- | --- | --- |
| this version | 0.72 | 0.79 | 0.55 |
| the version before (each note judged on its own) | 0.66 | 0.73 | 0.44 |
| the first version (one tempo per piece) | 0.53 | 0.63 | 0.28 |

These are F-measures (1.0 is perfect) with 70 ms of leeway. "Pulse" also accepts the
beat at twice, half, three times or a third of the annotated speed, which still reads.
Steady music does best (Bach: pulse 0.93); free-tempo Romantic music is hardest. Long,
expressive pieces usually need their bar lines checked: tell it the time signature and
tempo, or let the agent in `make` compare readings.

Which notes fall on a beat, and which start a bar, is judged by a small neural network
(90 KB, run in NumPy) that looks at some thirty notes either way. It learned from other
recorded performances and from folk tunes.

A single line (a violin, flute or voice alone) has no bass or chords to go by, so it is
harder. On the top line of those 210 performances, before → after the network and a steadier
beat for a single line:

| | Beats found | Pulse found | Bar lines found |
| --- | --- | --- | --- |
| top line of the piano performances | 0.53 → 0.58 | 0.58 → 0.64 | 0.28 → 0.29 |

Simple tunes come out better. On 807 folk songs and dances that were not used to build it
(from the collections that come with music21, performed by the computer with a player's
uneven timing, missed notes and all; `benchmarks/folk.py`):

| | Bar lines found | Time signature, tempo and bar lines right | Readable |
| --- | --- | --- | --- |
| the tune alone | 0.43 → 0.83 | 15% → 59% | 39% → 84% |
| with simple chords under it | 0.83 → 0.99 | 57% → 93% | 89% → 100% |

The chords there are plainer than a real accompaniment, so expect less of a real one.
Tunes in 6/8 gained the least, and their beats got a little worse: found 0.80 → 0.79 alone
(with chords, 0.92 as before), though more of their bar lines are right (0.42 → 0.78 and
0.92 → 0.99).

Of the tune alone, 12 in a hundred became readable when a note held for four beats or more
stopped putting the bars out of step (72% → 84%; in 4/4, 68% → 90%). The beat used to reach
over three beats at the most, so a whole note at the end of a line was counted as three and
every bar line after it came a beat late.

Told the time signature, as the page asks for it, the program gets the time signature, tempo
and bar lines of the tune alone right in 84% (it was 78% while a 2/2, a 2/4 or a slow 6/8 was
often given bars of half or a third of their length: 2/2 57% → 73%, 2/4 74% → 83%, 6/8 75% →
87%). Bars of half or twice the length count as readable, so that share did not grow with it
(88% → 87%). In about one tune in six, then, the bar lines of a violin alone still need a tap
on another placing.

**A built-in test set** of nine short public-domain pieces, performed with human-like
timing at one steady tempo and rendered with a piano soundfont:

| Note model | Notes found (F1) | Key right | Meter exact | Meter readable | Notes in the right place | Right length |
| --- | --- | --- | --- | --- | --- | --- |
| `piano` (optional extra) | 1.00 | 9 / 9 | 5 / 9 | 8 / 9 | 100% (5 pieces) | 99% |
| `general` (built in) | 0.93 | 9 / 9 | 4 / 9 | 8 / 9 | 93% (5 pieces) | 93% |

"Readable" means the score is correct but written another way than the original,
for example 4/4 with eighth notes where the composer wrote 2/4 with sixteenths.
The last two columns are measured on the pieces whose bar lines match: is each note
in the right spot of the right bar, and does it have the right note value.

When it is told the time signature and tempo (`--time`, `--bpm`, or the agent working
them out), the piano model gets the bars right in eight of the nine pieces, with every note
in place and 99% of them the right length. The ninth, the syncopated Entertainer, was right
before the network; its bar lines now need one tap on the page.

**Violin parts** are measured the same way (`benchmarks/violin.py`): the tunes above and
three pieces written for the purpose (a held melody over moving arpeggios, a waltz, a tune
down to the open G string), played on a violin with vibrato, over the piano or alone, and
written as a violin part with the time signature and tempo given (the middle three
columns over the pieces whose bar lines then match). The last two rows are the same
recordings made to sound like a video (`--room`): a room's reverb, a little noise, and
the Opus audio coding a video site stores:

| | Melody notes heard | Written in the right place | Written notes not in the melody | Right length | Meter readable unaided |
| --- | --- | --- | --- | --- | --- |
| violin with piano | 91% | 94% | 2% | 92% | 10 / 11 |
| violin alone | 93% | 98% | 0% | 96% | 7 / 11 |
| violin with piano, in a room | 84% | 88% | 8% | 83% | 10 / 11 |
| violin alone, in a room | 85% | 93% | 1% | 90% | 9 / 11 |

A violin alone gives the beat little to hold on to (no bass, no chords). Its bar lines
often still need `--time` and `--bpm`, and even then they land in the wrong place in 3 of
the 11 pieces, and in 4 of the 11 in a room. With a piano, the
piano's bass and chords carry the beat. Under the score, the page offers other placings
of the beats and bar lines ("Bar lines one beat later") to write it again from in a few
seconds; across these four sets, one of them puts the bar lines right in 5 of the 9
times they land wrong with the meter given (both with the piano, 3 of the 7 alone).
With only the time signature, which the page asks for next to the instrument, a violin
alone has its bar lines right in 6 of the 11 pieces, and in 2 more with one tap (in a room:
in 7). With nothing given it now does as well; before long notes were counted right it was
4 and 3 more (in a room, 5 and 1 more). With the piano, where one more piece now has its
bar lines right (Ode to Joy, heard less well than the rest), the averages in the table fell.

In a room the reverb blurs where notes start: 7 (alone) to 8 (with piano) more in a
hundred of the melody's notes are missed, and the piano's echo gets into the violin part
more often. A bow's attack is soft, and under a piano chord in a room the note model hears
it only faintly; the note's sound grows strong a tenth of a second or more later, which
put many violin notes a sixteenth late. A violin note heard only from its sound starts at
that faint attack: with the piano in a room, melody notes heard 75% → 82%, written in the
right place 80% → 85%, stray notes 16% → 10%; alone in a room, in the right place
81% → 86%, stray notes 5% → 2%; clean with the piano, heard 87% → 90%. Where the accompaniment's
chord is attacked a moment before the violin's note and keeps sounding under it, its top
note is not taken for the violin (with the piano in a room, in the right place 85% → 86%,
stray notes 10% → 9%; on the real recordings below, stray notes 34% → 32%).

**Real recordings.** `benchmarks/bach10.py` measures the same on ten Bach chorales played
by a real violinist with a clarinet, a saxophone and a bassoon on the other lines (the
Bach10 recordings, with each note's start checked by hand), written with only the time
signature given, as the page does. A note counts if it is heard within 100 ms, or written
with the right pitch where it is played (its place in the bar turned back into time by the
beats found, within 150 ms); bar lines count within 150 ms. The rhythm counts two notes
in a row, both written right, that stand as many beats apart as in the score:

| | Violin notes heard | Written with the right pitch and place | Written notes not the violin's | Rhythm right | Bar lines right (F) | After one tap | And two moves from a bar on |
| --- | --- | --- | --- | --- | --- | --- | --- |
| violin with three winds | 80% | 87% | 27% | 73% | 0.30 | 0.43 | 0.59 |
| violin alone | 88% | 96% | 6% | 81% | 0.41 | 0.44 | 0.61 |
| with three winds, in a room | 73% | 79% | 27% | 76% | 0.26 | 0.39 | 0.55 |
| alone, in a room | 80% | 90% | 4% | 83% | 0.30 | 0.41 | 0.68 |

A note that stands alone a sixteenth after or before a beat, and was played nearer to the beat
than that, is now written on it: a violin entering late after a breath gave a sixteenth rest
and a dotted note. That took the rhythm from 66% to 73% with the winds, 78% to 81% alone, and
72% to 76% and 79% to 82% in a room (on the held-out half 65% → 71%, 79% → 82%, 71% → 74% and
80% → 81%). One played squarely off the beat, as in a song, stays there.

Counting long notes right, which did so much for the folk tunes, did not help here, where
every line ends on a fermata: alone in a room the rhythm got better (69% → 79%) and the bar
lines worse (0.41 → 0.30), with the winds the rhythm got worse (71% → 66%) and the bar lines a
little worse (0.32 → 0.30, in a room 0.30 → 0.26). With ten pieces, one or two that fall the
other way after their first fermata move these averages by that much.

Over an accompaniment, a lower note that starts while the violin's note is still held is the
accompaniment's. The same was assumed of a violin alone, whose last note rings on in the room:
the next note, if lower, was left out, and often it was the long last note of a phrase. Every
note left out that way in the recordings looked at had really been played. A violin alone now keeps
them: in a room, written with the right pitch and place 82% → 90% on the chorales (84% → 91% on
the held-out half) and 89% → 93% in the violin benchmark, right length 85% → 90%; clean, 95% → 96%
on the chorales. Broken chords, whose notes ring on across the strings, are now told to be one line
too, because nearly every attack in them is a single note (97% or more alone, 93% at most in
MAESTRO's 1,276 piano performances). With other instruments nothing changed. What got worse is within a note or two:
the chorales' rhythm alone 80.8% → 80.5%, and stray notes alone in a room 3.2% → 3.4% on the held-out half.

The notes of a violin alone hold up: nine in ten are written with the right pitch in the
right place. Under winds that play in the violin's own register and attack with it,
more than a quarter of the notes written are theirs, mostly where the note model loses a
held violin note under them. The bar lines are the weak point: a chorale holds the end of every line (a
fermata), the held note is counted as if in time, and every bar line after it is out of
step; with a piano or a steadier tempo they come out much better (above), but rubato does
the same on a smaller scale. No placing of the whole piece mends that, so the page also
moves the bar lines from a given bar on, leaving out the beats the held note was counted
with and marking that note with a fermata: two such moves, where a reader sees the bars go
wrong, take the bar lines from 0.43 to 0.59 with the winds and from 0.44 to 0.61 alone
(last column). Leaving those beats out without being asked was tried and dropped: telling
a fermata from a written long note took assuming that the phrases end on the same beat
each time, as a hymn's do, and even kept to long holds that put right bar lines wrong in
the rendered violin pieces (with the meter given, 2 → 4 of 11 alone).

A held violin note over the piano is split only by a clear attack, which keeps a third or
more of the piano's stray notes out (written notes not in the melody 26% → 18% in a room,
11% → 7% clean) at the cost of about one note in a hundred that the violin really played
again (in the right place 94% → 93% clean, 81% → 80% in a room). Where the violin rests
for a moment, the top of the piano's arpeggio is not taken for it: a short note an octave
or more below the violin's line, with the piano playing around it, is left out (7% → 2%
clean, 18% → 16% in a room). A violin alone keeps such notes: there they are string
crossings.

A note the violin bows again on the same pitch has no attack the note model hears, and it
used to be written as one long note with the one before. As the bow turns, though, the
note's sound dips for a moment in every harmonic at once; in a room the echo makes a held
note's harmonics dip too as the vibrato moves them, but one at a time. The violin's top
line is now split where its first four harmonics all dip 7 dB or more. Of the repeated
notes in the Bach10 chorales, 25 of 50 are found with the winds (was 14) and 31 alone
(was 20); in the violin benchmark 9 and 13 of 30 clean (was 7 and 10), 6 and 5 in a room
(was 0 and 2). On the chorales, written with the right pitch in the right place
83% → 84% with the winds and 89% → 91% alone; in the violin benchmark 94% → 95% with the
piano, 86% → 88% in a room, right length 79% → 83% in a room, and a violin alone no longer
gets a stray note (4% → 0%; its 96% then was over the pieces whose bar lines
match, one fewer than before). The cost is in the bar lines. A chorale has only 36 to 40
violin notes, and one more found can tip the reading of the beat: with the time signature
given 0.33 → 0.31 with the winds, 0.27 → 0.23 alone and 0.20 → 0.18 alone in a room;
after one tap 0.47 → 0.46, 0.36 → 0.33 and 0.34 → 0.32; after two moves 0.55 → 0.53
alone (0.50 → 0.51 alone in a room); with nothing given 0.28 → 0.22 alone and
0.26 → 0.25 alone in a room (0.35 → 0.36 with the winds). In the violin benchmark the bar
lines of Ode to Joy played alone now land a beat off (the choice between the two placings
was nearly even before), which one tap on "Bar lines one beat later" puts right. A long
note bowed again in the middle, as players do in a fermata, is split too.

A shallower dip may be the bow or only the room. Several signs are now weighed together:
how far every harmonic dips, how far the sound comes back after it, and whether the note
model half hears an attack there, against how much the recording's own held notes waver.
A dip that passes is kept on the note, and the score plays the note anew there only where
it falls within a tenth of a beat of a beat, as a repeated note is bowed; off the beat the
note stays held. Repeated notes found: in the violin benchmark 9 → 13 of 30 with the piano
and 13 → 16 alone (6 and 5 in a room, as before); in the chorales 25 → 29 of 50 with the
winds, 10 → 14 with the winds in a room and 9 → 11 alone in a room (31 alone, as before).
In the violin benchmark written in the right place 95% → 96% with the piano and
96% → 98% alone, right length 91% → 93%, 92% → 94%, and 82% → 83% and 83% → 84% in a
room; on the chorales right pitch and place 85% → 86% with the winds, 79% → 80% and
82% → 83% in a room, and the rhythm 68% → 69% with the winds. The cost is in a room,
where a held note's swell can still fall on a beat: written notes not in the melody
8% → 9% with the piano in a room, and on the chorales 7% → 8% alone in a room (on the
held-out half 6.7% → 7.4% alone and 23.0% → 23.4% with the winds in a room). Letting the
fainter dips split a note wherever they fall was tried first and dropped: it found more,
but with the winds in a room the rhythm fell from 70% to 59%.

Winds or strings in the violin's register move under its notes: a note of theirs starts
while the violin's note still sounds and goes on under the violin's next one. Starting
near the end of the violin's note, it was taken for the violin's next note and written
between the two. A violin playing one line cannot sound under its own notes like that,
so where the violin's next note follows without a gap, the note between lies a
minor third or more below both, and another part sounds through its start, it is left
out. On the chorales, written notes not the violin's 32% → 29% with the winds and
31% → 28% in a room (on the held-out half 29% → 26% and 27% → 24%), with every other
figure the same. In the violin benchmark only one piece changed, the waltz with the piano
in a room: its stray notes 21% → 15%, but a melody note before a rest is now written on
through the rest, its echo heard as the note, where before the piano's stray note cut it
short (right length 91% → 82% for that piece, 83% → 82% over the eleven).

**What the violin part no longer does.** The last note's ringing is not written as notes
after the end (told by the sound falling 18 dB below the two seconds before it, without a new
attack). A recording tuned a fifth of a semitone or more away from A = 440 (an old record, a
flat piano, a video whose speed was changed) is brought to pitch before it is listened to: at
30 to 40 cents off, 13 to 37% of the notes found used to be others than in tune; now none to 12%. Quick notes under 110 ms are kept where at least four follow one another, so of
sixteenths at 160 a minute 89% are heard (it was 65%). The notes a violin alone plays below G3 are
raised instead of left out, triplet eighths are written in 2/2, one unevenly played pair is
not a triplet, the last bar is shortened by the pickup, D–D♯–E is not spelled D–E♭–E, and an
accidental is printed once in a bar.

A player's eighths come a little early or late, and one that comes late enough was written
a sixteenth after the beat: a chorale, which has no sixteenths, was written with dotted
eighths and sixteenths all through. How often the piece's attacks really sit halfway
between two eighths, and how far its timing wavers, are now fitted to the attacks
themselves, and an attack is written halfway only where that is the likelier reading.
Music that has sixteenths and plays them evenly keeps them: the rendered pieces are
written as before, Für Elise, the Entertainer and Greensleeves included. On the chorales
the rhythm is right between 60% → 68% of the notes in a row with the winds (58% → 63% on
the held-out half) and 68% → 70% in a room, and fewer notes are written out of place
(right pitch and place 84% → 85% with the winds, 78% → 79% in a room; not the violin's
29% → 27% and 28% → 26%). A violin alone was mostly written right already: right pitch
and place 91% → 92%, rhythm 74% (in a room 83% → 82% and 78%, a note or two fewer).

These are simple pieces, rendered rather than recorded. Real videos are harder:

- **The bar is the weak point.** Bars of three are often taken for bars of two or four
  (and the other way round), and free tempo can shift the bar lines. This is what the
  agent in `make` is for; with `quick`, `--time` and `--bpm` fix most cases, and the
  page (or the command) offers other placings of the bar lines to write it again from.
  A note held past its time (a fermata) puts every later bar line out of step; on the page
  they can be moved back from that bar on.
- **Songs with a band or vocals** come out as a rough piano reduction of everything
  that sounds, not as an arrangement.
- **Each staff has at most two voices.** A note held while others move keeps its length;
  three independent lines in one hand do not. Where the pedal or the room makes notes
  ring on, held notes can be overdone: `--one-voice` turns second voices off.
- **The split between the hands is a guess** based on what fits under each hand.
- **A violin part** (`--violin`) is the top line of what was heard, on one treble staff,
  moved by whole octaves into the violin's range (from the open G string up); a stray
  note below it goes up an octave on its own. While the violin holds a note, what the
  accompaniment plays under it is left out, and so is the top of an arpeggio heard in a
  short rest; where the violin rests longer, the accompaniment's top note can still get
  in. It uses the `general` note model unless you choose another: the piano model hears
  every instrument as a piano. It also listens for a violin: a pitch
  the line leaves and comes back to is a new note, even while the first one still rings,
  but over an accompaniment only a clear attack splits a held note; where the sound of a
  held top note dips in every harmonic at once, the bow turned and a new note starts (where
  it dips less, only on a beat).
  No bowings or fingerings.
- **A note repeated on the same pitch** is still often heard as one long note: the note
  model hardly marks the change of bow, and the dip in the sound as the bow turns, which a
  violin part listens for, is often too shallow, above all in a room, where the echo fills
  it. Of the 30 such notes in the violin benchmark 13 to 16 are found clean, 5 to 6 in a
  room; of the 50 in the Bach10 chorales, 29 to 31 clean and 11 to 14 in a room. A long
  note re-bowed in the middle is written as two, and in a room now and then a held note
  whose sound swells on a beat is too.
- No dynamics, pedal marks, fingering or lyrics.
- Nothing here has been checked against a real YouTube download yet (see below).

## Install

Needs Python 3.11 or newer and [ffmpeg](https://ffmpeg.org) (for video links, to play
the score back as MP3, and for the page to keep the recording to hear beside the score). The JavaScript runtime that YouTube downloads need
([Deno](https://deno.com)) is installed with it.

```bash
pip install -e .
```

For piano music, also install the piano model. It is much more accurate, and needs
PyTorch (about 200 MB for the CPU build):

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

```bash
pip install -e ".[piano]"
```

To hear violin parts played on a violin rather than a plain tone, download the violin
sound once (58 MB, of which 19 MB is kept):

```bash
video2sheet get-violin
```

Then see what is ready and what is missing:

```bash
video2sheet check
```

## Use

With the agent (sign in first, see [The agent](#the-agent)):

```bash
video2sheet make "https://www.youtube.com/watch?v=..."
```

```bash
video2sheet make recording.mp3 --hint "a slow waltz, played with a lot of rubato"
```

Without it:

```bash
video2sheet quick recording.mp3 --time 3/4 --key "G major"
```

Results go to `output/<name>/`:

| File | What it is |
| --- | --- |
| `score.pdf` | the sheet music, ready to print |
| `score.html` | the same pages in one web page |
| `score.musicxml` | open this in MuseScore, Sibelius, Dorico or Finale to edit |
| `score.mid` | the score as written, to listen to |
| `score.mp3` | the score as written, played back: listen along with the recording to hear a wrong note or rhythm (`score.wav` where ffmpeg is missing). A violin part is played on the violin sound once `get-violin` has fetched it |
| `report.md` | `make` only: what the agent chose, its confidence, and the bars to check |
| `performance.mid`, `notes.json` | `quick` only: the notes as played, before they were fitted to bars |
| `summary.json` | `quick` only: what was detected, and the alternatives that were considered |

Options for both commands (`--help` lists all):

| Option | Meaning |
| --- | --- |
| `--model piano\|general` | note model; default uses `piano` when installed |
| `--start 0:30 --end 2:15` | transcribe only part of the recording |
| `--time 6/8`, `--bpm 60`, `--key "A minor"` | what you already know; `quick` obeys, the agent starts from it |
| `--violin` | a violin part: the top line on one treble staff, in the violin's range |
| `--melody` | only the top line, on one staff |
| `--cookies-from-browser chrome` | use your browser's sign-in if the site asks for one |

`make` also takes `--hint "..."` (anything else worth knowing, repeatable) and
`--budget 3` (the most the agent may spend on the job, in dollars at list prices).
`quick` also takes `--finest 8th|16th|32nd`, `--no-triplets`, `--split PITCH`,
`--one-voice`, and `--reading N` and `--move-bars BEATS` (another placing of the beats and
bar lines; it prints the ones worth trying).

## The agent

`make` runs a [Claude Managed Agents](https://platform.claude.com/docs/en/managed-agents/overview)
session. Anthropic hosts the agent's reasoning loop; every tool it uses runs on your
computer. It has six tools: look up the video's details, detect the notes, re-rank the
rhythm with a meter or tempo of its choosing, build the score (with the bar lines moved if
they look shifted), look at pages or bars, and finish with a verdict.

Sign in once, with either of these:

```bash
ant auth login
```

```bash
export ANTHROPIC_API_KEY=...
```

The first run creates the agent in your account and saves its ID in
`~/.video2sheet/agent.json`; later runs reuse it, and it is updated in place when a new
version of this package changes its instructions. `video2sheet setup` does the same
without transcribing anything, and `video2sheet setup --new` starts over with a new
agent (after deleting the old one, or switching accounts).

What you should know before using it:

- **What leaves your computer.** The link (or the file's name, without its folder); the
  video's title, uploader, description and tags; the detected notes as text; images of
  the draft score; and whatever you put in the options. The audio is never uploaded.
- **Cost.** You pay Anthropic for the model's tokens plus a charge for the time the
  session is running. `--budget` (default $3) stops the session when that much has been
  spent; the last draft is still saved. The command prints what the run cost when the
  API reports it.
- **A monthly limit.** Set `V2S_MONTHLY_LIMIT=200` (or pass `--monthly-limit 200`) and
  `make` keeps a record of what it spends in `~/.video2sheet/spending.json`: a job's
  budget is lowered to what is left of the month, and no session starts once it is used
  up. A run whose cost could not be read counts at its full budget. The record covers
  only this program on this computer, so set a spend limit in the Claude Console as well.
- **History.** Anthropic keeps each session's transcript until you delete it. The
  command prints a link to it, which is also the place to see what the agent did.
- **Beta.** Managed Agents is a beta service and may change.
- **Not yet run for real.** The session loop is tested against a scripted copy of the
  API and against the SDK's own request checks, but the development machine had no
  Claude API account, so how well the agent's judgement improves a score is unmeasured.
  Treat the first runs as a trial and read `report.md`.
- The agent cannot hear the recording. It judges whether the page reads like music and
  agrees with the detected notes, and says so in its report.

### About video links

Downloading uses [yt-dlp](https://github.com/yt-dlp/yt-dlp). YouTube refuses
downloads from cloud servers and sometimes asks for a signed-in browser; on your own
computer it normally just works, and `--cookies-from-browser` covers the rest. This
project was developed on a cloud machine where YouTube blocks downloads, so the link
path is tested only up to the download itself.

Only transcribe music you have the right to: your own playing, public-domain works,
or recordings whose owner allows it. A site's terms of use may restrict downloading.

## The web page

```bash
printf "Page password: " && read -rs V2S_WEB_PASSWORD && echo && export V2S_WEB_PASSWORD
```

```bash
video2sheet serve
```

The first command asks for a password of your choosing, without showing it or keeping it
in your shell's history. The second serves http://localhost:8000: a form for a link or an
audio file, what to write it for (violin, piano or the melody) and the time signature if
you know it, more options folded away, and the finished scores. It is in Korean for a browser
set to Korean and in English otherwise; a link at the top changes it (`strings.py` holds the
words). A phone's own recordings (M4A, MOV, WebM) can be uploaded as they are. If the bar lines of a quick score are in the wrong place, a tap
under it writes it again from the same notes with the beats or bar lines placed another
way, in a few seconds. If they are right at first and go out of step later (often after a
long held note), give the bar where that starts and how far to move them ("From bar 12:
two beats later"); each line of the score starts with the number of its first bar. The
held note is then written at its length in the bar with a fermata over it. A wrong time
signature, key or title is put right the same way, a running job can be stopped, and a score
can be removed with everything kept of it. On a narrow screen the score is engraved again on
short lines that can be read without zooming; the PDF is always the full page. Above the score
a player plays it as written and marks the bar being played, in the score and in a strip of
its bars ("Bar 6 of 9"); tap a bar in either to play from there.
Two buttons switch it between the score and the recording, and the other goes on from the
same place in the same bar: play a bar of the recording, switch, and hear whether the score
says the same, so a wrong note or rhythm can be heard and found. The scores stay listed when
the page is restarted (they are kept in `--workdir`). The downloaded recording is deleted
once a score is written, and a small copy of it (mono MP3, about a third of a megabyte a
minute) is kept for the 20 scores listed on the home page; older scores keep only the score.
It fits a phone's screen and can be added to its home screen. The page is set in the
score's own manner: its words in TeX Gyre Schola (a Century Schoolbook, as engraved music
has long used), its clef, time signatures and tempo marks drawn with the score's music font,
on green felt like a violin case's, with rosin amber for what to press and the bar being
played. Without its script the browser's own player plays the sound.
Nothing works until the password is entered. Wrong passwords lock the door for a while,
a sign-in lasts 12 hours (30 days on a device you ask it to remember), one job runs at a
time, and agent jobs keep to the monthly limit and to `--max-budget` (default $3) each.
`--instrument violin` (or `V2S_INSTRUMENT=violin`) makes violin the first choice.

[docs/deploy.md](docs/deploy.md) explains how to reach it from anywhere. The easiest for
someone who only has a phone: a computer at home that stays on runs it in Docker
(`deploy/home/`), and Tailscale Funnel gives it a fixed address for free. It also covers a
quick Cloudflare tunnel from your own computer, a Hugging Face Space
(`deploy/huggingface/`), and keeping the password and the API key safe.

## How it works

The agent and `quick` use the same five steps; the agent repeats the last three until
the page reads well.

1. **Listen** – a neural network turns the audio into notes (pitch, start, end).
   `piano` is [Transkun](https://github.com/Yujia-Yan/Transkun); `general` is
   Spotify's [Basic Pitch](https://github.com/spotify/basic-pitch), run through ONNX.
2. **Find the beat** – the beat is followed attack by attack, letting the tempo drift
   as a player's does. How much each attack sounds like a beat or the start of a bar
   (bass notes, chords, long notes, changes of harmony) was learned from recorded
   piano performances, and separately for a single line such as a violin alone.
   Every reading of that path (beats per bar, where bar one starts, beats dividing in
   two or three, the pulse at twice or half the speed) is then scored by how well the
   notes fit it, and the best few are kept.
3. **Find the key** – from which pitches sound most.
4. **Write it down** – notes are snapped to the beat grid, split between the hands,
   given a second voice where one is held under another, spelled for the key (F♯ or
   G♭), and cut with ties wherever a note would hide the beat.
5. **Engrave** – [music21](https://github.com/cuthbertLab/music21) writes MusicXML and
   [Verovio](https://www.verovio.org) draws the pages.

Then the score is played back. A violin part goes to the solo-violin model of Magenta's
[DDSP](https://magenta.tensorflow.org/ddsp), which learned from a violinist's recordings
how a violin sounds at each pitch and loudness: its harmonics, the hiss of the bow and the
room. The notes are bowed as a player would: an attack with a little bite, a phrase that
grows towards its middle, a long note that swells and eases off, a change of bow between
notes (a clear one where the same pitch is played again), vibrato that comes in a moment
after a note starts, a last note that rings off into a rest. The timing stays exactly as
written, so the page can mark the bar being played. The model only sounds steady in a narrow
band of its loudness input, so it is always bowed there and the phrasing is put on the
sound it makes; and it was made at 16 kHz, so it is the violin from a few rows back.

Its harmonics are then set to a real violin's balance, measured on the Bach10 violinist
playing the same lines (`benchmarks/violin_sound.py`, fitted on the odd pieces). The model's
low notes had their second harmonic 6.5 dB above the fundamental where the violinist's are
level, which made them thin and, to the note model, an octave too high; low notes now get
up to 6 dB more fundamental, and every note a little more of its 4th to 7th harmonics and
less of its 8th to 12th. On the held-out pieces the first 12 harmonics come 2.6 dB from the
violinist's on average; the fundamental against the second, from D4 to G#4, is +4.9 dB
against the violinist's +4.8, and from A4 to E5 +5.3 against +3.5.

In a rest the model goes on being bowed and only its sound is turned off. It used to be given
silence there, which upset it: the notes after a rest lost their fundamental, sounded an octave
high and spoke a tenth of a second late. On 40 held-out folk tunes the note model now finds 96%
of the notes in its sound (was 80%), 3% of what it finds was not played (was 18%), and it hears
0.3 notes in a hundred an octave high (was 8.8). The harmonics came closer too (2.6 dB, was
4.3). The lowest notes, below C4, still have a fainter fundamental than the rest, and a long
note with vibrato is sometimes heard as two.

## Develop

```bash
pip install -e ".[dev]"
```

```bash
pytest
```

```bash
ruff check .
```

The tests run on Python 3.11, 3.12 and 3.13 without the piano extra, and on every pull
request (`.github/workflows/tests.yml`), along with the lint and a build of the Docker
image.

The benchmark needs a General MIDI soundfont (for example FluidR3_GM.sf2) and
`pip install --no-deps tinysoundfont`:

```bash
V2S_SOUNDFONT=/path/to/FluidR3_GM.sf2 python benchmarks/run.py --model piano
```

Add `--given-meter` to tell it each piece's time signature and tempo, which measures
the notation on its own. `benchmarks/violin.py` (same soundfont; `--solo` for the violin
alone, `--room` to make it sound like a video, which needs ffmpeg) measures violin parts.

`benchmarks/real.py` measures the beat and bar lines on 468 recorded performances
(the notes as played, no audio). It needs the MAESTRO v3 MIDI files and the ASAP beat
annotations, which are downloaded separately; the script's help says where from:

```bash
python benchmarks/real.py --maestro maestro-v3.0.0 --annotations asap/annotations/beats
```

It reports on the half of the pieces that was not used to fit the beat evidence;
`--half train` or `--half all` for the others. `--melody` keeps only the top line of each
performance, as a violin alone would play it.

`benchmarks/folk.py` measures the same on folk tunes from music21's corpus, alone or with
`--accompanied`, told the time signature with `--given-meter`, and needs nothing downloaded; it too reports the half not used for fitting.

`benchmarks/fit_evidence.py` fits the network that judges the beats
(`src/video2sheet/models/beat_evidence.npz`) on the training halves of both. It needs
PyTorch and the same downloads as `real.py`, and takes about ten minutes.

`benchmarks/bach10.py` measures violin parts on real recordings: the Bach10 chorales,
downloaded separately (its help says where from). Like `real.py` it reports the held-out
half (the even-numbered pieces) by default; fit on `--half train`:

```bash
python benchmarks/bach10.py --bach10 Bach10 [--solo] [--room]
```

`benchmarks/violin_sound.py` (same data, and the violin sound from `video2sheet get-violin`)
measures the violin that plays scores back against the Bach10 violinist: how close its
harmonics come, and how many notes the note model finds in it; `--tunes` plays it folk tunes
instead, which have rests, and needs no recordings. Changes to `voice.py` are judged by both,
on the held-out half by default.

## Credits

The Basic Pitch model file in `src/video2sheet/models/basic_pitch` is © 2022 Spotify AB,
Apache License 2.0. The violin sound is the solo-violin model of Google Magenta's DDSP
(Engel, Hantrakul, Gu and Roberts, *DDSP: Differentiable Digital Signal Processing*,
ICLR 2020); `get-violin` downloads its weights from Magenta's public storage, and they
are not part of this repository. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the
libraries this project builds on.
