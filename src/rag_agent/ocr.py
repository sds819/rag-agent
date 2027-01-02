"""The reading of a scan: the words of a picture of a page.

A scan is a picture of a page: the words of the document are inside the
picture, and a reader of words finds nothing there. The OCR program reads the
words of the picture — but it reads a picture, and a pdf is a description of a
page, not the page itself. So the page is drawn first: the rasterizer draws
it, the program reads the drawing, and the words come back with the place
each one stands in.

The place matters as much as the words: the reader of a pdf puts the words
back into paragraphs by where they stand, and the words of a scan go through
the same reader. A scan that is read is a page of the document like any
other — and like any other it may be wrong, so the page is named.

Two things are said when they are not there: the program is a program of the
machine (like the one that reads the old office files), and the rasterizer is
an extra of the package. A page that was not read is named, and never dropped
without a word.

The program of the machine speaks the tongue it speaks: the program of
tesseract answers with a table, the program of paddle answers with a file of
json. The agent asks in the ways it knows, and the way that answers is the
way the program speaks — so a heavier program may be pinned at the door
without the agent carrying it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from rag_agent import config, scan

PROGRAM = scan.PROGRAM
"""The program of the machine that reads the words of a picture."""

EXTRA = scan.EXTRA
"""The words that say how to get the rasterizer of a page."""

NOT_THERE = (
    "the OCR program {program} is not on this machine: it was looked for in the path of the "
    "process and in the bin of the environment"
)
"""What is said when the program of the machine is not there."""

DPI = 300
"""How many dots an inch of the page is drawn with.

Three hundred is the number the program is happiest with: less of it and the
small letters of a book are lost, more of it and the picture is a picture of
nothing but dust. The dots are the money of a book of pictures — the program
reads the dots and nothing else — so the user may ask for another number.
"""

LANGUAGES = ("chi_sim+eng", "eng")
"""The languages the program is asked for: the first one that is there.

The program answers that it does not know a language when the words of it are
not installed, so the plain one is asked again.
"""

CONFIDENCE = 30.0
"""How sure the program must be of a word to keep it.

The program says how sure it is of every word it finds. A word it is not
sure of is a guess, and a guess in the middle of a paragraph is a sentence
that was never written.
"""

GATE = 0.75
"""How sure the program must be of a word for the word to be sure of itself.

The program counts from 0 to 100, the user counts in shares: three words out
of four have to be sure of themselves. The words that are not sure of are
kept — the reading does not change — but they are marked as guesses, and the
document says which ones they are and where they stand (§7.3).

The share is the user's: `config set ocr_confidence 0.75`. The default is
the common one of the trade, and it has not been measured here (§16 R32).
"""

_FORCED: float | None = None
"""The gate in force, when somebody forces it.

The ruler measures the house's own standard and not the knob of the user: the
number of the guessed letters of a document is a number of the house, and the
knob of the user is not allowed to change the ruler.
"""

_TONGUE: dict[str, str] = {}
"""The tongue of every program of the machine that has answered.

The program of the machine is asked in the ways the agent knows, and the
way that answers is the way the program speaks. A program that has spoken
once is asked in that way first, and the other ways are asked after it.
"""

ASCENDER = 0.72
"""How much of a letter the ink of it is: the rest of it stands below."""

TIMEOUT = 120
"""How long the program may take for one page."""

PAGE = 3
"""The way the program reads the page: the blocks of the layout of the page."""

WORD = 5
"""The level of a row of the table of the program that is a word."""

DIALECTS = ("tesseract", "paddle")
"""The tongues the agent speaks to the program of the machine.

The program of tesseract takes the picture on its pipe and answers with a
table; the program of paddle takes a file and answers with a file of json.
They are asked in turn, and the one that answers is the one that reads — so
a heavier program may be pinned at the door without the agent carrying it.
"""

READERS = (PROGRAM, "paddleocr")
"""The names of the programs of the machine that read the words of a picture.

The one of the core is tesseract, the one at the door is paddle. Two
programs that go wrong in different ways are worth more than one program
twice: the places where they do not say the same thing are the places to
look again (§7.3).
"""

GAP = 1.4
"""How much bigger than its own height the blank between two lines must be
for the words below it to be a block of their own.

The program of paddle says a line at a time and says nothing about the
blocks of the layout, so the blocks are made here: the blank between two
lines is the loudest of the signs of the layout, and the words decide
whether the sentence ended there (§16 R30).
"""


class OcrError(RuntimeError):
    """The scan cannot be read."""

    reason: str
    """Why the scan was not read: the code of the way it failed.

    The code is a word of the house, so the user can be told the reason in
    his own language; the message of the exception is the detail, for the
    ones who read the logs.
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(detail or reason)
        self.reason = reason


@dataclass(frozen=True)
class Word:
    """A word of the picture: where it stands, and how sure the program is."""

    text: str
    left: float
    top: float
    width: float
    height: float
    confidence: float
    block: int = 0
    paragraph: int = 0
    line: int = 0


@dataclass(frozen=True)
class Guess:
    """A word the program was not sure of: the word, and where it stands.

    The place is the place of the page of the pdf, in points, and it is
    measured from the top of the page: the crop of the region is made with
    it, and the reader of the pdf puts the words back where they were.

    The guess is a word of the document — the reading does not change — and
    it says that it is a guess: a word the program was not sure of may be a
    word that was never written (§7.3).
    """

    text: str
    """The word the program found."""

    confidence: float
    """How sure the program was of it, from 0 to 100."""

    page: int
    """The page of the document the word stands on."""

    left: float
    """The place of the word, in points, from the left of the page."""

    top: float
    """The place of the word, in points, from the top of the page."""

    width: float
    """How wide the word is, in points."""

    height: float
    """How tall the word is, in points."""


@dataclass(frozen=True)
class Line:
    """A line of the page: the words that stand on one height, in points.

    The place is the place of the page of the pdf: the distance from the
    bottom of the page, so that the reader of the pdf can put the words back
    where they were. The top of the line is the distance from the top of the
    page and the width is how wide the line is: the crop of a region is made
    with them (§7.3).

    The block is the block of the layout the program found: a block is a
    paragraph of the page, and the program knows where one ends and the next
    begins even when the words of it stand at the same place.

    The guesses are the words of the line the program was not sure of: they
    are words of the document, and they are marked as guesses (§7.3).
    """

    x: float
    y: float
    size: float
    text: str
    width: float = 0.0
    """How wide the line is, in points."""

    top: float = 0.0
    """The place of the top of the line from the top of the page, in points."""

    block: int = 0
    guesses: tuple[Guess, ...] = ()


def available() -> bool:
    """Whether the program is on the machine."""
    return bool(program())


def program() -> str:
    """Where the OCR program is: the path the user pinned, the path of the
    machine, or the bin of the environment the agent runs in.

    The program is a program of the machine, and the machine keeps its
    programs in the bin of its environments. The environment the agent runs
    in may be a small room of its own — a virtual environment made in
    another one — so the room it was made in is looked in too. The path of
    the user is asked first: the user wins, as with the roles.
    """
    pinned = config.programs().get("ocr_program", "")
    if pinned and Path(pinned).exists():
        return pinned
    found = shutil.which(PROGRAM)
    if found:
        return found
    for directory in directories():
        candidate = directory / PROGRAM
        if candidate.exists():
            return str(candidate)
    return ""


def directories() -> list[Path]:
    """The bins of the machine the program of the machine may stand in.

    The environment the agent runs in, and the environment that environment
    was made in: the second one keeps the programs of the machine when the
    agent lives in a room of its own.
    """
    return [Path(sys.prefix) / "bin", Path(sys.base_prefix) / "bin"]


def programs_of() -> list[str]:
    """The programs of the machine that can read a picture.

    The program of the user comes first — the user wins, as with the roles
    — and the programs of the machine are looked for by their names after
    it. A program that is named twice is one program.

    Two programs that go wrong in different ways are worth more than one
    program twice: the places where they do not say the same thing are the
    places to look again (§7.3).
    """
    found: list[str] = []
    pinned = config.programs().get("ocr_program", "")
    if pinned and Path(pinned).exists():
        found.append(pinned)
    for name in READERS:
        where = shutil.which(name)
        if where and where not in found:
            found.append(where)
        for directory in directories():
            candidate = str(directory / name)
            if Path(candidate).exists() and candidate not in found:
                found.append(candidate)
    return found


def dpi() -> int:
    """How many dots an inch of the page is drawn with: the user's, or ours.

    The user pins the number in the file of the user, as with the models.
    A number that is not a number, or a number that is not a number of dots,
    is not pinned: the default is used, and the words of the book are the
    words the program reads at three hundred.
    """
    pinned = config.numbers().get("ocr_dpi")
    try:
        return int(pinned) if pinned else DPI
    except (TypeError, ValueError):
        return DPI


@contextmanager
def forced(value: float | None) -> Iterator[None]:
    """The gate in force for a while, and the gate of the user after it.

    The ruler asks for the gate of the house: the number of the guessed
    letters of a document is a number of the house, and the knob of the user
    is not allowed to change the ruler.
    """
    global _FORCED
    before = _FORCED
    _FORCED = value
    try:
        yield
    finally:
        _FORCED = before


def gate() -> float:
    """How sure a word has to be of itself, in the count of the program (0 to 100).

    The program says how sure it is of every word, from 0 to 100. The user
    says in shares: `config set ocr_confidence 0.75`. A share that is not a
    share is not pinned: the default is used, and the words of the book are
    the words the program is sure of at three words out of four.
    """
    if _FORCED is not None:
        return _FORCED
    pinned = config.numbers().get("ocr_confidence")
    try:
        share = float(pinned) if pinned is not None else GATE
    except (TypeError, ValueError):
        share = GATE
    if not 0.0 < share <= 1.0:
        share = GATE
    return share * 100.0


def parse(text: str) -> list[Word]:
    """The words of the table of the program: the ones it is sure of.

    The program answers with a table: one row for every shape it found, and
    one row for every word. The words are the rows of the fifth level, and
    the words it is not sure of are left out.
    """
    found: list[Word] = []
    for row in text.split("\n"):
        parts = row.split("\t")
        if len(parts) < 12:
            continue
        try:
            level = int(parts[0])
            block = int(parts[2])
            paragraph = int(parts[3])
            line = int(parts[4])
            left = float(parts[6])
            top = float(parts[7])
            width = float(parts[8])
            height = float(parts[9])
            confidence = float(parts[10])
        except ValueError:
            continue
        if level != WORD:
            continue
        word = parts[11].strip()
        if not word or confidence < CONFIDENCE:
            continue
        found.append(Word(word, left, top, width, height, confidence, block, paragraph, line))
    return found


def lines_of(words: list[Word], scale: float, height: float, page: int = 0) -> list[Line]:
    """The lines of the page: the words that stand on one height.

    The program says where every word stands in the picture, and the picture
    is bigger than the page by the scale: the place of a word is found by
    dividing. The picture is measured from the top and the page of a pdf is
    measured from the bottom, so the two are turned over.

    The size of a line is the size of its tallest word: the ink of a letter
    is shorter than the letter, and the reader of the pdf compares the sizes
    of the words with each other.

    The words the program was not sure of are kept in the line — a guess is
    still a word — and they are marked: the guess says where it stands, so
    that the region of it can be cut out of the page and read again by
    somebody else (§7.3).
    """
    groups: dict[tuple[int, int, int], list[Word]] = {}
    for word in words:
        groups.setdefault((word.block, word.paragraph, word.line), []).append(word)

    limit = gate()
    found: list[Line] = []
    for group in groups.values():
        left = min(word.left for word in group)
        found.append(
            Line(
                x=left / scale,
                y=height - max(word.top + word.height for word in group) / scale,
                size=max(word.height for word in group) / scale / ASCENDER,
                text=" ".join(word.text for word in group),
                width=(max(word.left + word.width for word in group) - left) / scale,
                top=min(word.top for word in group) / scale,
                block=group[0].block,
                guesses=_guesses_of(group, scale, page, limit),
            )
        )
    found.sort(key=lambda line: line.y, reverse=True)
    return found


def _guesses_of(group: list[Word], scale: float, page: int, limit: float) -> tuple[Guess, ...]:
    """The words of the line the program was not sure of.

    The words that are not sure of themselves are the guesses: they are
    words of the document, and the document has to say that they are guesses
    and where they stand (§7.3). Their place is in the points of the page,
    from the top of it: the crop of the region is made with it.
    """
    return tuple(
        Guess(
            text=word.text,
            confidence=word.confidence,
            page=page,
            left=word.left / scale,
            top=word.top / scale,
            width=word.width / scale,
            height=word.height / scale,
        )
        for word in group
        if word.confidence < limit
    )


def read(path: Path | str, number: int, dpi: int | None = None) -> list[Line]:
    """The words of a scanned page: the page is drawn, and the program reads it.

    The program is looked for before the page is drawn: a page that is drawn
    for a program that is not there buys nothing, and the drawing of a page
    is the expensive part of a book of pictures.

    The dots of the drawing are the user's, when the user said: the reader of
    a pdf asks once for the whole book, and every page is drawn the same way.
    """
    found = program()
    if not found:
        raise OcrError(scan.NO_PROGRAM, NOT_THERE.format(program=PROGRAM))
    picture, scale, height = _draw(path, number, DPI if dpi is None else dpi)
    return lines_of(_run(picture, found), scale, height, number)


def readings_of(path: Path | str, number: int, dpi: int | None = None) -> list[tuple[str, list[Line]]]:
    """The reading of a page by every program of the machine that answers.

    The page is drawn once and every program reads the same drawing: the
    drawing is the expensive part of a page of pictures, and two readers of
    two drawings are not two readers of one page.

    A program that does not answer is left out: there is nothing to say
    about a page it did not read.
    """
    picture, scale, height = _draw(path, number, DPI if dpi is None else dpi)
    found: list[tuple[str, list[Line]]] = []
    for program_path in programs_of():
        try:
            words = _run(picture, program_path)
        except OcrError:
            continue
        found.append((program_path, lines_of(words, scale, height, number)))
    return found


def drawn(path: Path | str, number: int) -> bytes:
    """The picture of a page: the page drawn, and nothing else.

    The drawing is asked for when the page is a drawing and not words: the
    model that sees wants to see the page, and not to read it. The program
    of the machine is not asked — it reads letters, and a page of curves has
    none.
    """
    picture, _scale, _height = _draw(path, number)
    return picture


def _draw(path: Path | str, number: int, dpi: int = DPI) -> tuple[bytes, float, float]:
    """The picture of a page: the page drawn, and how big the drawing is.

    The drawing is a picture of the page, and the scale says how many dots
    an inch of the page is worth. The height of the page is in points, the
    place of every word of the picture is in dots, and the two are put
    together by the scale.

    The picture is in colour: the program of the machine reads the letters
    and does not care about the colour, but the model that sees does — the
    colours of a chart are half of the chart.
    """
    try:
        import pymupdf
    except ImportError as error:
        raise OcrError(scan.NO_EXTRA, f"a scan needs the extra: {EXTRA}") from error

    # The rasterizer is not written in the typed way: it is a program of its
    # own, and the agent only asks it for a drawing.
    rasterizer: Any = pymupdf

    try:
        book = rasterizer.open(str(path))
    except Exception as error:
        raise OcrError(scan.NO_ANSWER, f"the page cannot be drawn: {error}") from error

    try:
        page = book[number - 1]
        picture = page.get_pixmap(dpi=dpi)
        width = page.rect.width
        scale = picture.width / width if width else 1.0
        return picture.tobytes("png"), scale, page.rect.height
    except Exception as error:
        raise OcrError(scan.NO_ANSWER, f"the page cannot be drawn: {error}") from error
    finally:
        book.close()


def _run(picture: bytes, found: str = "") -> list[Word]:
    """The words of the program: the picture goes in, the words come out.

    The program of the machine is asked in the ways the agent knows: the
    program of tesseract first, then the program of paddle. The way that
    answers is the way the program speaks, and a program that speaks
    neither is not a program that can read.
    """
    program_path = found or program()
    if not program_path:
        raise OcrError(scan.NO_PROGRAM, NOT_THERE.format(program=PROGRAM))

    reason = ""
    for dialect in _tongues_of(program_path):
        try:
            if dialect == "tesseract":
                words = _tesseract(picture, program_path)
            else:
                words = _paddle(picture, program_path)
        except _NoAnswer as error:
            reason = reason or str(error)
            continue
        _TONGUE[program_path] = dialect
        return words
    raise OcrError(scan.NO_ANSWER, f"the OCR program {program_path} did not answer: {reason}")


def _tongues_of(program_path: str) -> list[str]:
    """The ways a program of the machine is asked: the one it speaks first.

    A program that has answered once is asked in that way first: the
    program of paddle loads its models before it looks at the page, and
    asking it in the tongue of tesseract buys the load of the models and
    nothing else.
    """
    known = _TONGUE.get(program_path, "")
    if not known:
        return list(DIALECTS)
    return [known] + [one for one in DIALECTS if one != known]


class _NoAnswer(RuntimeError):
    """The program did not answer in the way it was asked.

    It is not the end of the road: the program of the machine may speak
    another tongue, and the other tongues are asked after this one.
    """


def _tesseract(picture: bytes, program_path: str) -> list[Word]:
    """The words of the program of tesseract: the picture goes in the pipe.

    The program is asked for a language, and the plain one is asked again
    when it does not know the first one: the words of the program are the
    words of the page, and a page of Chinese is not read in English.
    """
    reason = ""
    for language in LANGUAGES:
        command = [program_path, "stdin", "stdout", "-l", language, "--psm", str(PAGE), "tsv"]
        try:
            done = subprocess.run(command, input=picture, capture_output=True, timeout=TIMEOUT, check=False)
        except (OSError, subprocess.SubprocessError) as error:
            raise _NoAnswer(f"the OCR program {program_path} did not answer: {error}") from error
        if done.returncode == 0:
            return parse(done.stdout.decode("utf-8", "replace"))
        reason = done.stderr.decode("utf-8", "replace").strip()
    raise _NoAnswer(reason or f"the OCR program {program_path} did not answer")


def _paddle(picture: bytes, program_path: str) -> list[Word]:
    """The words of the program of paddle: the picture goes in as a file.

    The program of paddle takes a file and not a pipe, and it writes its
    answer in a file of json: it says where every line of the page stands
    and how sure it is of it.
    """
    with tempfile.TemporaryDirectory(prefix="rag-ocr-") as room:
        folder = Path(room)
        page = folder / "page.png"
        page.write_bytes(picture)
        answer = folder / "answer"
        command = [
            program_path,
            "ocr",
            "-i",
            str(page),
            "--save_path",
            str(answer),
            "--use_doc_orientation_classify",
            "False",
            "--use_doc_unwarping",
            "False",
            "--use_textline_orientation",
            "False",
        ]
        try:
            done = subprocess.run(command, capture_output=True, timeout=TIMEOUT, check=False)
        except (OSError, subprocess.SubprocessError) as error:
            raise _NoAnswer(f"the OCR program {program_path} did not answer: {error}") from error
        if done.returncode != 0:
            raise _NoAnswer(done.stderr.decode("utf-8", "replace").strip() or "the program did not answer")
        files = sorted(answer.glob("*_res.json")) if answer.exists() else []
        if not files:
            raise _NoAnswer(f"the OCR program {program_path} did not answer")
        try:
            said = json.loads(files[0].read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _NoAnswer(f"the answer of the OCR program {program_path} is not json: {error}") from error
    return _lines_of_paddle(said)


def _lines_of_paddle(said: Any) -> list[Word]:
    """The lines of the page, read by the program of paddle.

    The program says a line at a time: where the line stands and how sure
    it is of it. The sure is a number between zero and one, and the words
    of the agent count it by a hundred, so the same threshold means the
    same thing in the two programs.
    """
    if not isinstance(said, dict):
        return []
    res = said.get("res", said)
    if not isinstance(res, dict):
        return []
    texts = res.get("rec_texts", [])
    scores = res.get("rec_scores", [])
    boxes = res.get("rec_boxes") or res.get("rec_polys", [])
    found: list[Word] = []
    for number, text in enumerate(texts):
        score = float(scores[number]) if number < len(scores) else 0.0
        if score * 100 < CONFIDENCE:
            # A line the program is not sure of is a guess, and a guess in
            # the middle of a paragraph is a sentence that was never written.
            continue
        place = _place_of(boxes, number)
        if place is None:
            continue
        left, top, right, bottom = place
        found.append(Word(str(text), left, top, right - left, bottom - top, score * 100))
    return _blocks_of(found)


def _place_of(boxes: Any, number: int) -> tuple[float, float, float, float] | None:
    """Where a line of the page stands: the box of it, in dots of the picture.

    The program may say the box as four numbers or as four corners, and
    both are the place of the line.
    """
    if not isinstance(boxes, list) or number >= len(boxes):
        return None
    box = boxes[number]
    try:
        if len(box) == 4 and all(isinstance(number, (int, float)) for number in box):
            left, top, right, bottom = (float(number) for number in box)
            return left, top, right, bottom
        corners = [(float(point[0]), float(point[1])) for point in box]
        return (
            min(x for x, _ in corners),
            min(y for _, y in corners),
            max(x for x, _ in corners),
            max(y for _, y in corners),
        )
    except (TypeError, ValueError, IndexError):
        return None


def _blocks_of(words: list[Word]) -> list[Word]:
    """The blocks of the page: the runs of lines that stand together.

    The program of paddle says a line at a time and says nothing about the
    blocks of the layout, so the blocks are made here: a line that stands
    far from the line above it begins a block of its own. The words of the
    block are one block for the reader of the pdf, and whether the sentence
    ended there is the words' business (§16 R30).
    """
    found: list[Word] = []
    block = 0
    previous: Word | None = None
    for number, word in enumerate(words):
        if previous is not None:
            blank = word.top - (previous.top + previous.height)
            if blank > GAP * previous.height:
                block += 1
        found.append(replace(word, block=block, paragraph=block, line=number))
        previous = word
    return found
