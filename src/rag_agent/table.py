"""The shape of a table in markdown: the cells of a table as the chunker reads them.

A table in a document is not a list of lines: it is rows of cells, and the
chunker has to see the rows and the columns of them. The shape of the table is
therefore one table of markdown, and the same shape is given to a table of a
word document, of a sheet and of a file of comma-separated values.
"""

from __future__ import annotations


def cell(text: str) -> str:
    """The text of one cell, in one line, with the pipes kept inside the cell.

    A pipe inside a cell would end the cell early, and a line break inside a
    cell would end the row: both are put to one side.
    """
    return " ".join(str(text).split()).replace("|", "\\|")


def grid(rows: list[list[str]]) -> str:
    """The rows of cells as a table of markdown.

    The first row is the head of the table: a table of markdown has one, and
    the head of a document is the row that says what the columns are.
    """
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    lines = ["| " + " | ".join(rows[0] + [""] * (width - len(rows[0]))) + " |"]
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for row in rows[1:]:
        lines.append("| " + " | ".join(row + [""] * (width - len(row))) + " |")
    return "\n".join(lines)
