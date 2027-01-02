"""The programs of the machine that the tests write.

The OCR program is a program of the machine, and it is not always there. The
tests write one of their own — a program that answers with the table of the
test — and the path of the machine is pointed at it. The table is the way
the real program answers, so the words of a scan can be read without a
program at all.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag_agent import ocr

PAGE = (500.0, 700.0)
"""The page of the tests: its width and its height, in points."""

SCALE = ocr.DPI / 72
"""How many dots an inch of the page is worth: the points of the page by one."""


def table(lines: list[tuple[float, float, float, str] | tuple[float, float, float, str, int]]) -> str:
    """The table of the program: the words of a page, where the test puts them.

    The place of a word is in dots of the picture, and the picture is the page
    by the scale. The words of one line share the numbers of the block, of
    the paragraph and of the line, which is how the program says that they
    stand together. A line may say which block of the layout it stands in:
    the block is a paragraph of the page, and the program knows where one
    ends and the next begins.

    A line may say how sure the program is of it: the confidence of a line
    is the confidence of its words, and a word the program is not sure of is
    a guess (§7.3).
    """
    rows = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
    for number, line in enumerate(lines):
        x, y, size, text = line[:4]
        block = line[4] if len(line) > 4 else 1
        sure = line[5] if len(line) > 5 else 95.0
        left = round(x * SCALE)
        bottom = round((PAGE[1] - y) * SCALE)
        height = round(size * ocr.ASCENDER * SCALE)
        for piece in text.split(" "):
            rows.append(
                f"5\t1\t{block}\t1\t{number}\t{len(rows)}\t{left}\t{bottom - height}\t60\t{height}\t{sure}\t{piece}"
            )
            left += 60
    return "\n".join(rows) + "\n"


def program(tmp_path: Path, table: str, missing: str = "", always: bool = False) -> Path:
    """The OCR program of the machine: the one the test writes.

    The program answers with the table of the test. A program that does not
    know a language says so and stops, the way the real one does.
    """
    path = tmp_path / "tesseract"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"missing = {missing!r}\n"
        f"always = {always!r}\n"
        "if always or (missing and missing in sys.argv):\n"
        "    sys.stderr.write('Failed loading language\\n')\n"
        "    raise SystemExit(1)\n"
        f"sys.stdout.write({table!r})\n"
    )
    path.chmod(0o755)
    return path


def paddle_program(
    tmp_path: Path,
    lines: list[tuple[float, float, float, str]],
    sure: float = 0.99,
) -> Path:
    """The program of paddle: the one the test writes.

    The program of paddle takes a file and not a pipe, and it writes its
    answer in a file of json: it says where every line of the page stands
    and how sure it is of it. It does not speak the tongue of tesseract, so
    it stops when it is asked in that one.
    """
    said = []
    for x, y, size, _text in lines:
        left = round(x * SCALE)
        bottom = round((PAGE[1] - y) * SCALE)
        height = round(size * ocr.ASCENDER * SCALE)
        said.append([left, bottom - height, left + 400, bottom])
    answer = {
        "rec_texts": [line[3] for line in lines],
        "rec_scores": [sure] * len(lines),
        "rec_boxes": said,
    }
    path = tmp_path / "paddleocr"
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "if 'stdin' in sys.argv:\n"
        "    raise SystemExit(1)\n"
        "args = sys.argv[1:]\n"
        "picture = args[args.index('-i') + 1]\n"
        "folder = args[args.index('--save_path') + 1]\n"
        "Path(folder).mkdir(parents=True, exist_ok=True)\n"
        "name = Path(picture).stem\n"
        f"Path(folder, name + '_res.json').write_text(json.dumps({answer!r}), encoding='utf-8')\n"
    )
    path.chmod(0o755)
    return path


def on_the_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The program of the machine is the one of the test, and the first of the path."""
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")


def without_the_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The machine has no program at all: the path is empty, and the bins
    of the environments are bins with nothing in them.

    The program of the machine is looked for in the path and in the bins of
    the environments, so a machine that has no program is a machine whose
    path is empty and whose bins are empty.
    """
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(ocr, "directories", lambda: [])
