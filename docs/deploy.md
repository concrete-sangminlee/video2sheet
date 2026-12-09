# Putting the web page online

`video2sheet serve` runs a small web page: paste a link or choose an audio file, press a
button, and download the score. Nobody can use it without the password, which you
choose and keep in the `V2S_WEB_PASSWORD` environment variable. It is never written to
disk, and it must not go into this repository or any file you share.

There are two ways to put it online:

| | Your own computer + a tunnel | A Hugging Face Space |
| --- | --- | --- |
| Cost | free | free (the basic CPU) |
| Video links | work | usually refused by YouTube; upload the audio instead |
| Available | while your computer is on | always (it sleeps after two days unused and wakes on the next visit) |
| Its address | changes each start with a quick tunnel; fixed with a named one | fixed |
| Speed | your computer's | two shared CPU cores: a few minutes per song with the piano model |

Your own computer is the better choice if it is often on: video links only work from
a home connection, and nothing about the page is kept anywhere else.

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

## Option 1: your own computer and a tunnel

Install video2sheet as the [README](../README.md#install) describes, then check that
everything is in place:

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
one is made each time. For an address that stays the same, use a
[named Cloudflare tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/get-started/)
(needs a domain on Cloudflare) or [Tailscale Funnel](https://tailscale.com/kb/1223/funnel)
(`tailscale funnel 8000`, free, with an address under `ts.net`).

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

## Option 2: a Hugging Face Space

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
- The page signs you out after 12 hours. **Sign out** ends it sooner.
- Anyone with the password can spend your API credit up to the monthly limit; jobs
  that use the agent are capped by the amount you enter on the page, and the page will
  not take more than `--max-budget` (default $3) for one job.
- Stop the tunnel, or pause the Space, when you do not need the page.
