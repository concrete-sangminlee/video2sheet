# Putting the web page online

`video2sheet serve` runs a small web page: paste a link or choose an audio file, press a
button, and open the score. It works on a phone. Nobody can use it without the password,
which you choose and give to the page in the `V2S_WEB_PASSWORD` environment variable.
The program never writes it down, and it must not go into this repository or any file
you share.

There are three ways to put it online:

| | A computer at home that stays on | Your computer, now and then | A Hugging Face Space |
| --- | --- | --- | --- |
| Cost | free | free | free (the basic CPU) |
| Video links | work | work | usually refused by YouTube; upload the audio instead |
| Available | always | while you run it | always (it sleeps after two days unused) |
| Its address | fixed (Tailscale Funnel) | new each time (quick tunnel) | fixed |
| Speed | that computer's | your computer's | two shared CPU cores: a few minutes per song |

Video links only work from a home connection: YouTube refuses most downloads from
servers. For someone who should just paste a YouTube link on their phone and get the
score, use a computer at home.

To show what the page looks like without running it, `demo/site` is a copy with four
finished scores that any static host can serve; [demo/README.md](../demo/README.md) puts it
on Vercel in four steps. It cannot make scores: a host like Vercel runs no note model or
ffmpeg, and no job of several minutes.

## Before you start

- **Choose a password** of at least 8 characters (longer is better) that you use nowhere
  else. Five wrong tries from one address lock that address out for 15 minutes, and 30
  wrong tries in an hour from anywhere lock everyone out for up to an hour, so guessing
  is slow; a long password makes it hopeless.
- **For the Claude agent** (the second choice on the page), have a Claude API key ready,
  from the Claude Console (platform.claude.com). The first choice, `Quick`, needs no key and
  costs nothing.
- **Set a monthly limit.** `V2S_MONTHLY_LIMIT=200` stops the agent once $200 has been
  spent in a calendar month (at list prices, as the API reports them; a run whose cost
  could not be read counts at its full budget). It counts only what this program spends
  from that machine. Set a spend limit in the Claude Console too: that one holds whatever
  happens to this machine's records.

## Option 1: a computer at home, for phones anywhere

Any computer that can stay on will do: a Mac mini, an old laptop on its charger, a
Windows PC. The page runs in Docker, comes back by itself after a restart, and
[Tailscale Funnel](https://tailscale.com/kb/1223/funnel) gives it a fixed HTTPS address
that works from any phone, for free.

1. **Keep the computer awake.** On a Mac: System Settings → Energy (on a laptop,
   Battery → Options), turn on *Prevent automatic sleeping when the display is off*. On
   Windows: Settings → System → Power → *When plugged in, put my device to sleep after*:
   Never. The screen may still turn off.
2. **Install [Docker Desktop](https://www.docker.com/products/docker-desktop/)** and, in
   its Settings → General, turn on *Start Docker Desktop when you sign in*. (After the
   computer restarts, someone has to sign in to it once for Docker to start.)
3. **Get the program and write its settings.** In a terminal:

   ```bash
   git clone https://github.com/concrete-sangminlee/video2sheet.git
   ```

   ```bash
   cd video2sheet/deploy/home && cp .env.example .env && chmod 600 .env
   ```

   Open `.env` in a text editor and fill it in: the page password (a new one, used
   nowhere else, between the two quotes), and, only if you want the Claude agent on the page, your API key.
   `V2S_INSTRUMENT=violin` makes the page write violin parts unless told otherwise
   (`piano` and `melody` are the other choices). The file stays on this computer: git
   ignores it, so it never goes into the repository. Do not put it in a synced folder.
4. **Start it.** The first build takes about ten minutes:

   ```bash
   docker compose up -d --build
   ```

   Open http://localhost:8000 on that computer to try it. `docker compose ps` should show
   it as `healthy`; `docker compose logs` shows what it did.
5. **Give it an address.** Install [Tailscale](https://tailscale.com/download) on the
   same computer and sign in (a free personal account). Then:

   ```bash
   tailscale funnel --bg 8000
   ```

   The first time, it prints a link to allow Funnel for your account; open it, allow it,
   and run the command again. It prints the page's address,
   `https://<computer-name>.<your-tailnet>.ts.net`. `--bg` keeps it on, also after a
   restart; `tailscale funnel status` shows it, and `tailscale funnel --https=443 off`
   takes the page off the internet again. (On a Mac with the Tailscale app, the command
   is `/Applications/Tailscale.app/Contents/MacOS/Tailscale` if `tailscale` is not found.)
6. **On the phone**, open that address, enter the password and leave *Keep me signed in
   on this device* ticked: the phone stays signed in for 30 days. Then add it to the
   home screen: on an iPhone, Safari's Share button → *Add to Home Screen*; on Android,
   Chrome's ⋮ menu → *Add to Home screen*. From then on: tap the icon, paste the YouTube
   link, press **Make the score**, and open the PDF when it is ready (about a minute
   for a short piece). The page is in Korean on a phone set to Korean and in English
   otherwise; the link at the top changes it.

If YouTube refuses a video, the page says so: record the music with the phone (a voice memo
or a video will do) and upload that file instead.

When video links stop working (YouTube changes often, and its downloader follows within
days), fetch the newest downloader:

```bash
docker compose build --build-arg DOWNLOADER=$(date +%F) && docker compose up -d
```

To move to a new version of video2sheet, run `git pull`, then
`docker compose up -d --build`. Scores, sign-ins and the spending record are kept in
the `data` volume through both, and the page lists the earlier scores again when it
starts. A job that was cut off by the restart is marked so; make it again. The
downloaded audio is deleted as soon as a score is written, so each score takes about a
megabyte, and a small copy of the recording (about a third of a megabyte a minute) is kept
for the 20 most recent scores, to hear beside them.

Instead of Tailscale, a [named Cloudflare tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/get-started/)
pointed at `http://localhost:8000` also gives a fixed address, on a domain of your own.

## Option 2: your own computer, now and then

Install video2sheet as the [README](../README.md#install) describes, with
`video2sheet get-violin` if violin scores should be played back on a violin (the Docker
images below do that themselves), then check that everything is in place:

```bash
video2sheet check
```

Put the secrets in environment variables for this terminal only. `read -rs` (bash or
zsh) asks for each one without showing it or saving it in your shell's history:

```bash
printf "Page password: " && read -rs V2S_WEB_PASSWORD && echo && export V2S_WEB_PASSWORD
```

```bash
printf "Claude API key: " && read -rs ANTHROPIC_API_KEY && echo && export ANTHROPIC_API_KEY
```

```bash
export V2S_MONTHLY_LIMIT=200
```

On Windows, in PowerShell 7:

```powershell
$env:V2S_WEB_PASSWORD = Read-Host -MaskInput "Page password"
```

```powershell
$env:ANTHROPIC_API_KEY = Read-Host -MaskInput "Claude API key"
```

```powershell
$env:V2S_MONTHLY_LIMIT = "200"
```

Start the page. It listens only on this computer:

```bash
video2sheet serve
```

Open http://localhost:8000 to try it. To reach it from your phone or anywhere else, open
a second terminal and start a [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/)
(install `cloudflared` first: `brew install cloudflared` on a Mac,
`winget install --id Cloudflare.cloudflared` on Windows):

```bash
cloudflared tunnel --url http://localhost:8000
```

It prints an address like `https://some-random-words.trycloudflare.com`. That is your
link: it uses HTTPS, needs no account, and stops working when you stop the tunnel. A new
one is made each time. For an address that stays the same, see Option 1.

Cloudflare refuses uploads larger than 100 MB on its free plan. A song's audio is far
smaller, but a long video file may not be; upload the audio, or use the link.

### The same in Docker

The repository's `Dockerfile` builds the page with both note models and ffmpeg. With the
three variables set as above:

```bash
docker build -t video2sheet .
```

```bash
docker run -d --name video2sheet -p 127.0.0.1:8000:8000 -v video2sheet-data:/data -e V2S_WEB_PASSWORD -e ANTHROPIC_API_KEY -e V2S_MONTHLY_LIMIT video2sheet
```

`-e NAME` without a value passes the variable from your terminal, so the secrets never
appear on the command line. The `video2sheet-data` volume keeps the monthly spending
record, the agent's ID and the finished jobs; without it the record starts again at
zero whenever the container is replaced. Then start the tunnel as above.

## Option 3: a Hugging Face Space

1. Sign in at [huggingface.co](https://huggingface.co), choose **New Space**, give it a
   name, and pick **Docker** (blank template) and the free **CPU basic** hardware. Public
   is fine: the Space's files hold no secrets, and the page asks for the password.
2. Upload the two files in [`deploy/huggingface/`](../deploy/huggingface) of this
   repository (`Dockerfile` and `README.md`) to the Space, replacing its own README.
3. In the Space's **Settings → Variables and secrets**, add these as **secrets** (not
   variables, which anyone can read):
   - `V2S_WEB_PASSWORD`: your page password
   - `ANTHROPIC_API_KEY`: your Claude API key (only for the agent)

   and this one as a variable:
   - `V2S_MONTHLY_LIMIT`: `200`
4. The Space builds (about five minutes) and starts. Open it through its direct
   address, `https://<your-name>-<space-name>.hf.space` (also shown under **Embed this
   Space** in the Space's menu). The page refuses to be shown inside another site, so
   the Space's own page on huggingface.co shows an empty frame.

Good to know:

- A Space's disk is wiped when it restarts, and with it the finished jobs and the
  monthly spending record; this is when the Console's own spend limit matters. If you
  add persistent storage to the Space, it is mounted at `/data`, where the page keeps
  them.
- It builds the `main` branch. To pick up a new version, use **Factory rebuild** in the
  Space's settings; to stay on one version, set `VIDEO2SHEET_VERSION` in the Dockerfile
  to a tag or commit.
- YouTube refuses most downloads from servers like these, so upload the audio instead.

## Keeping it safe

- Only you should know the password. If it was ever written somewhere others can read
  (a chat, a shared note, a commit), choose a new one: change the variable or the
  Space's secret and restart the page. Everyone who was signed in is signed out.
- The page signs you out after 12 hours, or after 30 days on a device where *Keep me
  signed in* was ticked. **Sign out** ends it sooner. A new password signs everyone
  out, remembered devices too.
- On a computer at home, `deploy/home/.env` holds the password and the API key. Keep it
  readable only by you (`chmod 600 .env`), out of synced folders, and never commit it.
- Anyone with the password can spend your API credit up to the monthly limit; jobs
  that use the agent are capped by the amount you enter on the page, and the page will
  not take more than `--max-budget` (default $3) for one job.
- Stop the tunnel, or pause the Space, when you do not need the page.
- Wrong passwords hold up new sign-ins for a while (see "Before you start"), but a phone
  that is already signed in keeps working: someone guessing cannot lock out the people
  who use the page.
