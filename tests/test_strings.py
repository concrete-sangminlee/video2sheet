"""The page's Korean: every sentence the page can show has one, and its blanks match."""

import ast
from pathlib import Path
from string import Formatter

import pytest

from video2sheet import strings
from video2sheet.strings import KOREAN, t

SOURCE = Path(strings.__file__).parent
ON_THE_COMMAND_LINE = ("Set a password", "The instrument must be one of", "This needs ffmpeg", "There is no file at",
                       "YouTube refused the download")  # never shown on the page
NOT_READ = ("Nothing to send", "The range lies past", "The bar lines can move by")  # not shown, or tested in test_web


@pytest.fixture
def korean():
    strings.speak("ko")
    yield
    strings.speak("en")


def blanks(text):
    return {name for _, name, _, _ in Formatter().parse(text) if name}


def constants(node):
    """The sentences an argument can be: a string, or either side of a choice between two."""
    if isinstance(node, ast.IfExp):
        return constants(node.body) + constants(node.orelse)
    return [node.value] if isinstance(node, ast.Constant) and isinstance(node.value, str) else []


def test_the_blanks_match():
    for english, korean_text in KOREAN.items():
        assert blanks(korean_text) <= blanks(english), english


def test_every_sentence_of_the_page_has_its_korean():
    calls = [node for node in ast.walk(ast.parse((SOURCE / "web.py").read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "t"]
    said = [text for call in calls for text in constants(call.args[0])]
    assert len(said) > 60
    assert [text for text in said if text not in KOREAN] == []


@pytest.mark.parametrize("name", ["web.py", "audio.py"])
def test_every_refusal_has_its_korean(name, korean):
    missing = []
    for node in ast.walk(ast.parse((SOURCE / name).read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("ValueError", "AudioError", "Refused") and node.args):
            continue
        message = node.args[0]
        parts = message.values if isinstance(message, ast.JoinedStr) else [message]
        text = "".join(str(part.value) if isinstance(part, ast.Constant) else "2" for part in parts
                       if isinstance(part, (ast.Constant, ast.FormattedValue)))
        if text and not text.startswith(ON_THE_COMMAND_LINE + NOT_READ) and t(text) == text:
            missing.append(text)
    assert missing == []


def test_finished_sentences_are_read_back(korean):
    assert t("Written again: 3/4; F# minor; new title.") == "다시 쓴 악보: 3/4; 올림바단조; 새 제목."
    assert t("Moved down 2 octaves to fit the violin.") == "바이올린 음역에 맞게 2옥타브 아래로 옮겼어요."
    assert t('Listening to "Up {0} in 3 bars" (3.2 min)...') == '"Up {0} in 3 bars" 듣는 중 (3.2분)...'
    assert t("Bb major") == "내림나장조" and t("Something nobody wrote") == "Something nobody wrote"


def test_english_is_left_alone_and_the_browser_decides():
    assert t("Sign in") == "Sign in" and strings.words() == ""
    assert strings.preferred("fr;q=0.9, ko-KR, en") == "ko"
    assert strings.preferred("en-GB,ko;q=0.5") == "en" and strings.preferred(None) == "en"
