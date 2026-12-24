# The password-protected web page (video2sheet serve), with both note models.
#
#   docker build -t video2sheet .
#   docker run -d --name video2sheet -p 127.0.0.1:8000:8000 -v video2sheet-data:/data \
#     -e V2S_WEB_PASSWORD -e ANTHROPIC_API_KEY -e V2S_MONTHLY_LIMIT=200 video2sheet
#
# Secrets come in as environment variables when the container starts; none are baked
# into the image. /data keeps the monthly spending record, the agent's ID and the jobs:
# mount a volume there, or the spending record starts again at zero on every restart.
FROM python:3.12-slim

# pip gives up on a server that is silent for 15 seconds, which ends the whole build.
ENV PIP_DEFAULT_TIMEOUT=100 PIP_RETRIES=10

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-liberation fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# PyTorch first, from the CPU-only index (the default wheel brings GPU libraries, ~3 GB).
RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

WORKDIR /opt/video2sheet
COPY pyproject.toml README.md THIRD_PARTY_NOTICES.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[piano]"

# The violin sound violin scores are played back with (Magenta's DDSP solo-violin model).
ENV VIDEO2SHEET_MODELS=/opt/video2sheet/models
RUN video2sheet get-violin

# YouTube changes often, and yt-dlp (which downloads from it) follows within days. A new
# value here fetches the newest yt-dlp without rebuilding the rest:
#   docker build --build-arg DOWNLOADER=$(date +%F) ...
ARG DOWNLOADER=as-installed
RUN pip install --no-cache-dir --upgrade "yt-dlp[default,deno]"

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /data \
    && chown app:app /data
USER app

ENV VIDEO2SHEET_HOME=/data \
    PORT=8000 \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=5s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=4)"

CMD ["sh", "-c", "exec video2sheet serve --host 0.0.0.0 --port \"$PORT\" --workdir /data/jobs"]
