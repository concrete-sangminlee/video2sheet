# The demo

`site/` is the web page as it looks with four finished scores, saved as plain files, so
it can be put online where nothing runs, such as Vercel or GitHub Pages. Its form does
nothing. The scores open, play, mark the bar being played and switch to the recording
there, just as on the real page. The pages in Korean are under `ko/`; the link at the top
goes from one language to the other.

YouTube cannot be downloaded where it was built. So each recording was played by the
page's own violin (`voice.py`) from a public-domain tune's notes, with a player's small
unevenness: Amazing Grace, Greensleeves, Ode to Joy and the Minuet in G. Each score is what the page then
wrote from that recording with the time signature chosen in the form, unedited. (Twinkle, Twinkle, Little Star is left out:
its bar lines still come out half a bar off.)

## Put it on Vercel

1. Sign in at <https://vercel.com> (a GitHub account will do) and choose **Add New… →
   Project**.
2. Import this repository. Vercel may ask to be allowed to see it: allow it for this
   repository only.
3. Next to **Root Directory**, choose **Edit**, pick `demo/site` and press **Continue**.
4. Leave **Framework Preset** at **Other** and the build and install commands empty.
   Press **Deploy**.

A minute later it is at an address like `https://video2sheet-….vercel.app`. Every push to
`main` that changes `demo/site` puts the new version up. It has no password, as nothing on
it is private; search engines are asked to stay away (`robots.txt`).

This is only the look of the page. Making scores needs the note model, ffmpeg and a few
minutes of work per song, which a host like Vercel does not run: see
[docs/deploy.md](../docs/deploy.md) for putting the real page online.

## Build it again

After a change to the page, with the violin sound downloaded (`video2sheet get-violin`):

```bash
python demo/build.py
```

It runs the real page on this computer with a password made up for the run, makes the
four scores and writes `demo/site` afresh. Name pieces from `benchmarks/pieces.py` to make
others.
