# A Hugging Face Space for the password-protected web page. The Space holds only this
# file and README.md; the program is installed from GitHub when the Space builds.
# Set the secrets in the Space's settings (see docs/deploy.md); none belong in this file.
FROM python:3.12-slim

# pip gives up on a server that is silent for 15 seconds, which ends the whole build.
ENV PIP_DEFAULT_TIMEOUT=100 PIP_RETRIES=10

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-liberation fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

# A branch, tag or commit of https://github.com/concrete-sangminlee/video2sheet
ARG VIDEO2SHEET_VERSION=main
RUN pip install --no-cache-dir \
    "video2sheet[piano] @ https://github.com/concrete-sangminlee/video2sheet/archive/${VIDEO2SHEET_VERSION}.zip"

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

CMD ["sh", "-c", "exec video2sheet serve --host 0.0.0.0 --port \"$PORT\" --workdir /data/jobs"]
