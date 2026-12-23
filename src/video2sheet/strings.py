"""The web page's words in Korean. The page and everything behind it are written in English; what a
person reads goes through `t` on its way out, which leaves it alone unless the page is in Korean.

`KOREAN` is keyed by the English sentence. Words in braces are filled in: `t` gets them as
arguments, or reads them back out of a finished sentence (an error, a line of a job's progress),
so what is kept of a job is English and is shown in the language of whoever looks at it.
"""

from __future__ import annotations

import functools
import json
import re
from contextvars import ContextVar
from string import Formatter

LANGUAGES = {"en": "English", "ko": "한국어"}
_language: ContextVar[str] = ContextVar("language", default="en")
_NESTED = {"label", "key", "way", "moved", "model", "field", "why", "confidence"}  # words translated too
_NUMBERS = {"count", "bars", "bpm", "number", "last", "first", "pages", "minutes", "limit"}

KOREAN = {
    # signing in, the frame of every page
    "Sign in": "들어가기",
    "Sign out": "나가기",
    "Sheet music from a video link or a recording.": "영상 링크나 녹음으로 악보를 만들어요.",
    "Password": "비밀번호",
    "Keep me signed in on this device for 30 days": "이 기기에서 30일 동안 로그인 유지",
    "Wrong password.": "비밀번호가 맞지 않아요.",
    "Too many wrong passwords. Try again in {minutes} minute(s).":
        "비밀번호를 여러 번 잘못 입력했어요. {minutes}분 뒤에 다시 해 주세요.",
    "Not found": "찾을 수 없음",
    "Not found.": "찾을 수 없어요.",
    "No such job.": "그런 악보가 없어요.",
    "No such file.": "그런 파일이 없어요.",
    "Back": "돌아가기",
    "Too large": "너무 큰 파일",
    "That file is too large. Send a shorter recording, or only its sound.":
        "파일이 너무 커요. 더 짧은 녹음이나 소리만 보내 주세요.",
    "That file is empty. Choose the recording again.": "빈 파일이에요. 녹음 파일을 다시 골라 주세요.",
    "Something went wrong": "문제가 생겼어요",
    "Something went wrong here.": "문제가 생겼어요.",
    # the form
    "Make sheet music": "악보 만들기",
    "From a video link or a recording.": "영상 링크나 녹음 파일로 만들어요.",
    "YouTube link": "유튜브 링크",
    "Paste the link here (https://youtu.be/...)": "여기에 링크를 붙여 넣으세요",
    "Or a recording": "또는 녹음 파일",
    "Written for": "어떤 악보로",
    "Violin": "바이올린",
    "Piano": "피아노",
    "Melody only": "멜로디만",
    "Time signature": "박자",
    "Work it out": "알아서 찾기",
    "If you know the time signature, choose it: the bar lines come out right far more often, above all for a violin "
    "alone.": "박자를 알면 골라 주세요. 마디줄이 훨씬 잘 맞아요. 특히 바이올린 혼자 연주한 곡이 그래요.",
    "Make the score": "악보 만들기",
    "More options": "자세한 설정",
    "How": "만드는 방법",
    "Quick: one pass, free, a minute or two": "빠르게: 한 번에, 무료, 1~2분",
    "With the Claude agent: it checks the pages and tries again where they look wrong (slower; uses your Claude API "
    "credit)": "Claude 에이전트와 함께: 악보를 보고 이상한 곳을 다시 써요 (느리고, Claude API 크레딧을 써요)",
    "Most the agent may spend ($)": "에이전트가 쓸 수 있는 최대 금액 ($)",
    "Note model": "음을 찾는 모델",
    "Best for the score": "악보에 맞게",
    "Piano recordings": "피아노 녹음",
    "Any instrument": "모든 악기",
    "What you already know": "이미 아는 것",
    "Beats per minute": "빠르기 (1분에 몇 박)",
    "Key": "조",
    "Start at": "시작 시각",
    "Stop at": "끝 시각",
    "Title": "제목",
    "the video's title": "영상 제목 그대로",
    "Anything else the agent should know": "에이전트에게 더 알려 줄 것",
    "e.g. a slow waltz, played with a lot of rubato": "예: 느린 왈츠, 루바토가 많음",
    "Only transcribe music you have the right to: your own playing, public-domain works, or recordings whose owner "
    "allows it.": "악보로 옮겨도 되는 음악만 쓰세요. 직접 한 연주, 저작권이 끝난 곡, 주인이 허락한 녹음이 그래요.",
    "Recent scores": "최근 악보",
    "Nothing yet. The scores you make are listed here.": "아직 없어요. 만든 악보가 여기에 나와요.",
    "The agent has spent ${spent} from here in {month}. No monthly limit is set.":
        "{month}에 에이전트가 쓴 금액: ${spent}. 월 한도는 정해지지 않았어요.",
    "The agent has spent ${spent} of the ${limit} monthly limit in {month}.":
        "{month}에 에이전트가 쓴 금액: ${spent} (월 한도 ${limit}).",
    "waiting": "기다리는 중",
    "being written": "쓰는 중",
    "ready": "완성",
    "stopped early": "중간에 멈춤",
    "did not work": "실패",
    "just now": "방금",
    "{count} min ago": "{count}분 전",
    "{count} h ago": "{count}시간 전",
    "yesterday": "어제",
    "{count} days ago": "{count}일 전",
    "YouTube video": "유튜브 영상",
    # sending the form
    "Sending...": "보내는 중...",
    "That did not work. Try again.": "잘 안 됐어요. 다시 해 주세요.",
    "The connection was lost before everything was sent. Try again.": "다 보내기 전에 연결이 끊겼어요. 다시 해 주세요.",
    # a score's page
    "Make another": "다른 악보 만들기",
    "Waiting for {count} job(s) ahead of it.": "앞에 {count}개가 있어서 기다리고 있어요.",
    "Starting...": "시작하는 중...",
    "Working... this page refreshes by itself. Transcribing takes about as long as the music.":
        "만드는 중이에요. 화면은 저절로 바뀌어요. 곡 길이만큼 걸려요.",
    "Done.": "다 됐어요.",
    "Stopped early.": "중간에 멈췄어요.",
    "It did not work.": "만들지 못했어요.",
    "No connection. Trying again...": "연결이 끊겼어요. 다시 연결하는 중...",
    "Stop": "그만하기",
    "Stopping... this can take a moment.": "멈추는 중이에요. 잠시 걸릴 수 있어요.",
    "Open the sheet music (PDF)": "악보 열기 (PDF)",
    "Listen to the score as written and compare it with the recording:":
        "악보대로 연주한 소리를 듣고 녹음과 비교해 보세요.",
    "Play the score as written or the recording, and switch between them: the other goes on from the same place in the "
    "bar. The bar being played is marked; tap a bar to play it.":
        "악보대로 연주한 소리와 녹음을 번갈아 들어 보세요. 바꿔도 같은 자리에서 이어져요. 연주되는 마디가 표시되고, "
        "마디를 누르면 "
        "거기부터 나와요.",
    "Listen to the score as written and compare it with the recording. The bar being played is marked; tap a bar to "
    "play from there.":
        "악보대로 연주한 소리를 듣고 녹음과 비교해 보세요. 연주되는 마디가 표시되고, 마디를 누르면 거기부터 나와요.",
    "What to play": "들을 소리",
    "The score": "악보",
    "The recording": "녹음",
    "Play": "재생",
    "Pause": "멈춤",
    "Bar": "마디",
    "{count} bars": "{count}마디",
    "{count} bar": "{count}마디",
    "Bar {number} of {last}": "{number} / {last}마디",
    "{count} pages": "{count}쪽",
    "{count} page": "{count}쪽",
    "Other files": "다른 파일",
    "Progress": "진행 과정",
    "Sheet music (PDF)": "악보 (PDF)",
    "MusicXML (open in MuseScore, Sibelius, Dorico, Finale)": "MusicXML (MuseScore, Sibelius, Dorico, Finale에서 열기)",
    "MIDI of the score": "악보의 MIDI",
    "Web page of the score": "악보 웹 페이지",
    "The score played back": "악보를 연주한 소리",
    "Agent's report": "에이전트의 보고서",
    "MIDI as played": "연주 그대로의 MIDI",
    # writing it again
    "Bar lines in the wrong place?": "마디줄이 안 맞나요?",
    "Write it again with the beats or bar lines placed another way. It takes a few seconds; nothing is downloaded "
    "again.": "박이나 마디줄을 다르게 놓고 다시 써요. 몇 초면 되고, 다시 내려받지 않아요.",
    "Right at first, but out of step from some bar on (often after a long held note)? Move the bar lines from that bar "
    "on. Each line of the score starts with the number of its first bar.":
        "처음엔 맞다가 어느 마디부터 어긋나나요? (길게 끄는 음 다음에 자주 그래요) 그 마디부터 마디줄을 옮기세요. "
        "악보의 각 줄 "
        "앞에 첫 마디 번호가 있어요.",
    "From bar": "몇 번째 마디부터",
    "Bar lines": "마디줄",
    "Write it again with these bar lines": "이 마디줄로 다시 쓰기",
    "Something else to correct?": "다른 것을 고칠까요?",
    "Change what is wrong, and it is written again in a few seconds.": "틀린 것을 바꾸면 몇 초 안에 다시 써요.",
    "Write it again": "다시 쓰기",
    "Change the time signature, the key or the title first.": "박자, 조, 제목 중에서 바꿀 것을 먼저 바꿔 주세요.",
    "new title": "새 제목",
    "Written again: {label}.": "다시 쓴 악보: {label}.",
    "from bar {number} on, bar lines {moved}": "{number}마디부터 마디줄을 {moved}",
    "Bar lines {moved}": "마디줄을 {moved}",
    "{meter} at {bpm} bpm": "{meter}, 1분에 {bpm}박",
    "half a beat later": "반 박 뒤로",
    "half a beat earlier": "반 박 앞으로",
    "one beat later": "한 박 뒤로",
    "one beat earlier": "한 박 앞으로",
    "one and a half beats later": "한 박 반 뒤로",
    "one and a half beats earlier": "한 박 반 앞으로",
    "two beats later": "두 박 뒤로",
    "two beats earlier": "두 박 앞으로",
    "three beats later": "세 박 뒤로",
    "three beats earlier": "세 박 앞으로",
    "four beats later": "네 박 뒤로",
    "four beats earlier": "네 박 앞으로",
    "five beats later": "다섯 박 뒤로",
    "five beats earlier": "다섯 박 앞으로",
    "{count} beats later": "{count}박 뒤로",
    "{count} beats earlier": "{count}박 앞으로",
    "That score can no longer be written again; make it again from the start.":
        "그 악보는 이제 다시 쓸 수 없어요. 처음부터 다시 만들어 주세요.",
    "The notes of that score are gone; make it again from the start.":
        "그 악보의 음 기록이 없어졌어요. 처음부터 다시 만들어 주세요.",
    "Give the number of a bar of this score, from {first} to {last}.":
        "이 악보의 마디 번호를 {first}부터 {last} 사이로 적어 주세요.",
    "The bar lines can move by 1 beat.": "마디줄은 1박만 옮길 수 있어요.",
    "The bar lines can move by 1 to {count} beats.": "마디줄은 1박에서 {count}박까지 옮길 수 있어요.",
    # removing it
    "Remove this score": "이 악보 지우기",
    "Its files are deleted from the computer that runs this page. This cannot be undone.":
        "이 페이지를 돌리는 컴퓨터에서 파일이 지워져요. 되돌릴 수 없어요.",
    "Remove it": "지우기",
    "Wait until this score is finished, or stop it first.": "악보가 끝날 때까지 기다리거나, 먼저 멈춰 주세요.",
    "Another score is being written from this one. Wait until it is finished.":
        "이 악보로 다른 악보를 쓰고 있어요. 끝난 다음에 지워 주세요.",
    # what a finished job says
    "{bars} bars, {meter}, {key}, {bpm} bpm, {pages} page(s).": "{bars}마디, {meter}, {key}, 1분에 {bpm}박, {pages}쪽.",
    "Moved {way} {count} octave to fit the violin.": "바이올린 음역에 맞게 {count}옥타브 {way} 옮겼어요.",
    "Moved {way} {count} octaves to fit the violin.": "바이올린 음역에 맞게 {count}옥타브 {way} 옮겼어요.",
    "up": "위로",
    "down": "아래로",
    "{count} note below the open G string was raised an octave.": "G현보다 낮은 음 {count}개를 한 옥타브 올렸어요.",
    "{count} notes below the open G string were raised an octave.": "G현보다 낮은 음 {count}개를 한 옥타브 올렸어요.",
    "The recording is damaged or breaks off, so part of the music may be missing.":
        "녹음이 손상됐거나 중간에 끊겨서 음악 일부가 빠졌을 수 있어요.",
    "Its last draft was saved, unreviewed.": "마지막 초안을 저장했어요. 검토는 하지 않았어요.",
    # its progress
    "Getting the audio...": "소리를 가져오는 중...",
    'Listening to "{title}" ({minutes} min)...': '"{title}" 듣는 중 ({minutes}분)...',
    "Found {count} notes with the {model} model. Working out the beat and key...":
        "음 {count}개를 찾았어요 ({model} 모델). 박자와 조를 찾는 중...",
    "general": "모든 악기",
    "piano": "피아노",
    "Writing the score again from the {count} notes heard before...": "전에 찾은 음 {count}개로 악보를 다시 쓰는 중...",
    "Writing the score: {meter}, {key}, {bpm} beats per minute...": "악보 쓰는 중: {meter}, {key}, 1분에 {bpm}박...",
    # what can go wrong
    "The budget": "에이전트가 쓸 금액",
    "{field} must be a number.": "{field}: 숫자로 적어 주세요.",
    "{field} must be between {low} and {high}.": "{field}: {low}에서 {high} 사이로 적어 주세요.",
    "Choose quick or the agent.": "빠르게 만들지 에이전트로 만들지 골라 주세요.",
    "Unknown note model.": "모르는 모델이에요.",
    "Unknown time signature.": "모르는 박자예요.",
    "Unknown instrument.": "모르는 악기예요.",
    "Cannot read the key {text}. Write it like \"G major\", \"F# minor\" or \"Bb\".":
        "조 {text}을(를) 읽을 수 없어요. \"G major\"나 \"F# minor\"처럼 적어 주세요.",
    "Cannot read the time {text}. Write it like \"90\" or \"1:30\".":
        "시각 {text}을(를) 읽을 수 없어요. \"90\"이나 \"1:30\"처럼 적어 주세요.",
    "The end time must be later than the start time.": "끝 시각은 시작 시각보다 뒤여야 해요.",
    "The recording is {length} long, so there is nothing after {start}.":
        "녹음은 {length} 길이라서 {start} 뒤에는 아무것도 없어요.",
    "The form could not be read.": "보낸 내용을 읽을 수 없어요. 다시 해 주세요.",
    "Give a video link or choose an audio file.": "영상 링크를 붙여 넣거나 녹음 파일을 골라 주세요.",
    "The link must start with https://": "링크는 https:// 로 시작해야 해요.",
    "The file is larger than {size} MB.": "파일이 {size} MB보다 커요.",
    "Give an audio or video file ({kinds}).": "소리나 영상 파일을 골라 주세요 ({kinds}).",
    "The recording could not be saved: the disk of the computer that runs this page is full.":
        "녹음을 저장하지 못했어요. 이 페이지를 돌리는 컴퓨터의 디스크가 가득 찼어요.",
    "Too many jobs are waiting already. Try again when one has finished.":
        "이미 여러 악보가 기다리고 있어요. 하나가 끝나면 다시 해 주세요.",
    "You stopped this one.": "이 악보는 직접 멈췄어요.",
    "The page was restarted before this score was finished. Make it again.":
        "악보가 끝나기 전에 페이지가 다시 시작됐어요. 다시 만들어 주세요.",
    "YouTube refused this video. Save its sound or record it on your phone, and upload the file here instead.":
        "유튜브가 이 영상을 내주지 않았어요. 소리를 저장하거나 휴대폰으로 녹음해서 파일로 올려 주세요.",
    "This video is private, removed or not available in your region.":
        "비공개이거나 지워졌거나 이 지역에서 볼 수 없는 영상이에요.",
    "The video site could not be reached. Check the connection and try again in a minute.":
        "영상 사이트에 연결하지 못했어요. 인터넷을 확인하고 잠시 뒤에 다시 해 주세요.",
    "This link is not a video page that can be downloaded.": "이 링크는 내려받을 수 있는 영상이 아니에요.",
    "Nothing could be loaded from this link. Check the address.":
        "이 링크에서 아무것도 가져오지 못했어요. 주소를 확인해 주세요.",
    "Could not get the video: {reason}": "영상을 가져오지 못했어요: {reason}",
    "This link is a playlist. Give the link of one video.": "재생목록 링크예요. 영상 하나의 링크를 넣어 주세요.",
    "This is a live stream; it can be transcribed once it has ended.":
        "실시간 방송이에요. 방송이 끝난 다음에 만들 수 있어요.",
    "This video is {minutes} minutes long, too long to download. Give the link of a shorter one.":
        "영상이 {minutes}분이라 내려받기에 너무 길어요. 더 짧은 영상을 넣어 주세요.",
    "That is {minutes} minutes of music; the limit is {limit}. Choose a part of it with Start at and Stop at (--start "
    "and --end on the command line).":
        "음악이 {minutes}분이에요. {limit}분까지 할 수 있어요. 자세한 설정에서 시작 시각과 끝 시각으로 일부만 골라 "
        "주세요.",
    "The download took too long and was stopped. Try again later, or give the file itself.":
        "내려받는 데 너무 오래 걸려서 멈췄어요. 나중에 다시 하거나 파일을 올려 주세요.",
    "The download finished but produced no audio file.": "내려받았지만 소리가 없었어요.",
    "{name} could not be read as audio. Use a WAV, MP3, FLAC, OGG, M4A or MP4 file.":
        "이 파일에서 소리를 읽지 못했어요. WAV, MP3, FLAC, OGG, M4A, MP4 파일을 써 주세요.",
    "This recording is damaged and cannot be read. Save it again as MP3.":
        "녹음이 손상되어 읽을 수 없어요. MP3로 다시 저장해 주세요.",
    "Almost no notes were found in this audio. It may be silent, speech, or percussion only.":
        "음을 거의 찾지 못했어요. 소리가 없거나, 말소리이거나, 타악기만 있는 것 같아요.",
    "Too few notes to find a beat.": "음이 너무 적어서 박자를 찾을 수 없어요.",
    "No steady beat could be found in these notes. Try another tempo, or leave the tempo out.":
        "일정한 박을 찾지 못했어요. 다른 빠르기를 적거나 비워 두세요.",
    "The disk of the computer that runs this is full. Remove a score you no longer need, or free some space, then try "
    "again.": "이 페이지를 돌리는 컴퓨터의 디스크가 가득 찼어요. 필요 없는 악보를 지운 다음 다시 해 주세요.",
    "ffmpeg is needed to extract audio from a video. Install it (https://ffmpeg.org) and try again.":
        "이 페이지를 돌리는 컴퓨터에 ffmpeg가 없어요. 설치한 다음 다시 해 주세요 (https://ffmpeg.org).",
    "The piano model is not installed on the computer that runs this page. Choose another note model.":
        "이 페이지를 돌리는 컴퓨터에 피아노 모델이 없어요. 음을 찾는 모델을 다른 것으로 골라 주세요.",
    # the agent
    "The Claude agent is not set up on the computer that runs this page. Choose Quick, which works without it.":
        "이 페이지를 돌리는 컴퓨터에 Claude 에이전트가 준비되지 않았어요. '빠르게'를 골라 주세요.",
    "This month's limit for the Claude agent is used up. Choose Quick, or wait for next month.":
        "이번 달 Claude 에이전트 한도를 다 썼어요. '빠르게'를 고르거나 다음 달에 해 주세요.",
    "The Claude API refused the request: {reason}": "Claude API가 요청을 거절했어요: {reason}",
    "Budget lowered to ${budget} to stay within this month's limit of ${limit}.":
        "이번 달 한도 ${limit}에 맞춰 예산을 ${budget}로 줄였어요.",
    "The spending record {path} cannot be read ({reason}). Fix or delete it.":
        "쓴 금액의 기록을 읽을 수 없어요 ({reason}). 파일을 고치거나 지워 주세요: {path}",
    "The spending record is in use. If nothing else is running, delete {lock}.":
        "쓴 금액의 기록을 다른 프로그램이 쓰고 있어요. 돌고 있는 것이 없으면 이 파일을 지워 주세요: {lock}",
    "{summary} Confidence: {confidence}.": "{summary} 확신: {confidence}.",
    "{summary} Confidence: {confidence}. Cost: ${cost} at list prices.":
        "{summary} 확신: {confidence}. 비용: ${cost} (정가 기준).",
    "high": "높음",
    "medium": "보통",
    "low": "낮음",
    "The agent stopped early: {why}.": "에이전트가 중간에 멈췄어요: {why}.",
    "The agent stopped early: {why}. Cost: ${cost} at list prices.":
        "에이전트가 중간에 멈췄어요: {why}. 비용: ${cost} (정가 기준).",
    "it reached its budget": "예산을 다 썼어요",
    "the Claude API kept failing": "Claude API가 계속 실패했어요",
    "the model declined to continue": "모델이 더 하지 않겠다고 했어요",
    "the session was terminated": "세션이 끝났어요",
    "the connection was lost": "연결이 끊겼어요",
    "you stopped it": "직접 멈췄어요",
    "it ended its turn without saving a result": "결과를 저장하지 않고 끝냈어요",
    "Something went wrong: {reason}": "문제가 생겼어요: {reason}",
}

_LETTERS = {"C": "다", "D": "라", "E": "마", "F": "바", "G": "사", "A": "가", "B": "나"}
_KEY = re.compile(r"([A-G])([#b]?) (major|minor)")


def speak(language: str) -> None:
    """The language of what `t` returns from here on, in this thread."""
    _language.set(language if language in LANGUAGES else "en")


def language() -> str:
    return _language.get()


def preferred(accept: str | None) -> str:
    """The first language of a browser's Accept-Language header that the page speaks."""
    for one in (accept or "").split(","):
        code = one.split(";")[0].strip().lower().split("-")[0]
        if code in LANGUAGES:
            return code
    return "en"


@functools.cache
def _patterns() -> list[tuple[re.Pattern, str]]:
    """The sentences with words filled in, as expressions that read those words back out; the
    ones with most words of their own first."""
    found = []
    for english, korean in KOREAN.items():
        parts = list(Formatter().parse(english))
        if any(name for _, name, _, _ in parts):
            own = "".join(
                re.escape(text) + (f"(?P<{name}>{'[0-9.]+' if name in _NUMBERS else '.+?'})" if name else "")
                for text, name, _, _ in parts
            )
            found.append((sum(len(text) for text, *_ in parts), re.compile(own, re.DOTALL), korean))
    return [(pattern, korean) for _, pattern, korean in sorted(found, key=lambda one: -one[0])]


def _filled(template: str, values: dict) -> str:
    return template.format(**{
        name: "; ".join(t(part) for part in str(value).split("; ")) if name in _NESTED else value
        for name, value in values.items()
    })


def t(text: str, **values) -> str:
    """`text` in the page's language, with `values` filled in. A finished sentence is recognised
    by its pattern; one that is not known stays as it is."""
    if _language.get() == "en":
        return text.format(**values) if values else text
    if values:
        return _filled(KOREAN.get(text, text), values)
    if text in KOREAN:
        return KOREAN[text]
    key = _KEY.fullmatch(text)
    if key:
        letter, sign, mode = key.groups()
        return f"{ {'#': '올림', 'b': '내림', '': ''}[sign]}{_LETTERS[letter]}{'장조' if mode == 'major' else '단조'}"
    for pattern, korean in _patterns():
        found = pattern.fullmatch(text)
        if found:
            return _filled(korean, found.groupdict())
    return text


# What the page's scripts write; they look their words up here (data-words on <body>).
_SCRIPTS = ("Sending...", "That did not work. Try again.",
            "The connection was lost before everything was sent. Try again.", "No connection. Trying again...",
            "That file is too large. Send a shorter recording, or only its sound.",
            "Play", "Pause", "{count} bars", "{count} bar", "Bar {number} of {last}")


def words() -> str:
    """The scripts' words in the page's language, as JSON; empty in English."""
    return "" if _language.get() == "en" else json.dumps({one: KOREAN[one] for one in _SCRIPTS}, ensure_ascii=False)
