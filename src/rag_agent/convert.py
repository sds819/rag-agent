"""The conversion of the old formats of the office: the `.doc` and the `.ppt`.

The old binary formats have no reader that can be trusted, but the office
itself reads them: LibreOffice opens a `.doc` and writes a `.docx`. The agent
calls the office, and reads the result with the reader it already has.

The office is a program of the machine, not a package of the agent: it is
looked for on the PATH and in the places where it is installed. If it is not
there, the error says so, and says where it was looked for — a file the user
asked for is a file the user meant.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ON_THE_PATH = ("soffice", "libreoffice")
"""The names the office has on the PATH."""

IN_THE_PLACES = (
    "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    "/Applications/OpenOffice.app/Contents/MacOS/soffice",
    "/usr/bin/soffice",
    "/usr/lib/libreoffice/program/soffice",
    r"C:\Program Files\LibreOffice\program\soffice.exe",
    r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
)
"""The places the office lives in, when it is not on the PATH."""

TIMEOUT = 120
"""How long the conversion may take: an office that hangs is not waited for forever."""


class ConversionError(RuntimeError):
    """The office did not convert the file."""


def binary() -> str:
    """The office of this machine: the program that opens the old formats."""
    for name in ON_THE_PATH:
        found = shutil.which(name)
        if found:
            return found
    for place in IN_THE_PLACES:
        if Path(place).is_file():
            return place
    looked = ", ".join((*ON_THE_PATH, *IN_THE_PLACES))
    raise ConversionError(f"the office is not on this machine: it is LibreOffice, and it was looked for in {looked}")


def run(path: Path, target: str, room: Path, output: str = "") -> Path:
    """The file converted into the new format: the `.docx` of a `.doc`.

    The office is called with a profile of its own, so that it does not fight
    with the office the user has open, and it is called without a window.

    The target may say more than the format: the office takes the options of
    the filter with it, the way it does on the command line. The name of the
    file that is written is given by the caller, because the name of the
    target is then not the name of a file.
    """
    office = binary()
    profile = (room / "profile").as_uri()
    command = [
        office,
        "--headless",
        "--norestore",
        "--nolockcheck",
        "--nofirststartwizard",
        f"-env:UserInstallation={profile}",
        "--convert-to",
        target,
        "--outdir",
        str(room),
        str(path),
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except subprocess.TimeoutExpired as error:
        raise ConversionError(f"the office did not answer in {TIMEOUT} seconds") from error
    except OSError as error:
        raise ConversionError(f"the office could not be run: {error}") from error
    found = room / (output or f"{path.stem}.{target}")
    if not found.is_file():
        raise ConversionError(f"the office did not write '{found.name}': {said(done.stderr)}")
    return found


def said(stderr: str) -> str:
    """The words of the office, when it says why it did not do the work."""
    words = [line.strip() for line in str(stderr or "").splitlines() if line.strip()]
    return words[-1] if words else "it said nothing"
