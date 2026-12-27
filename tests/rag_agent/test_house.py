"""The house: the layer is read, never written, and only by one module."""

from __future__ import annotations

from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "rag_agent"


def _modules() -> list[Path]:
    """Every module of the agent."""
    return sorted(SRC.glob("*.py"))


def _text(path: Path) -> str:
    """The source of a module."""
    return path.read_text(encoding="utf-8")


def test_only_the_compat_module_knows_the_layer():
    """The layer is behind one door."""
    for path in _modules():
        if "models_access" in _text(path):
            assert path.name == "compat.py", f"{path.name} reaches for the layer on its own"


def test_no_module_of_the_agent_reads_a_key():
    """A secret is never read here: the layer finds it."""
    for path in _modules():
        if path.name == "compat.py":
            continue
        assert "api_key" not in _text(path), f"{path.name} touches a key"


def test_no_module_of_the_agent_opens_the_home_of_the_layer():
    """The files of the layer are the business of the layer."""
    for path in _modules():
        assert ".model-access" not in _text(path), f"{path.name} looks in the home of the layer"


def test_the_reader_of_the_pdf_is_the_same_everywhere():
    """The extra of the pdf asks for one version of the reader.

    The words of a page are not the same words under pypdf 6.x and under
    pypdf 7.x: two environments that read a book differently hold two
    different books. The extra of the pdf therefore says which line of the
    reader it wants.
    """
    import tomllib

    here = Path(__file__).resolve().parents[2]
    with (here / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    extras = project["project"]["optional-dependencies"]
    wanted = [line for line in extras["pdf"] if line.strip().startswith("pypdf")]
    assert wanted, "the extra of the pdf does not ask for a reader of its own"
    assert ">=" in wanted[0], f"the extra of the pdf does not hold the reader to a line: {wanted[0]}"


def test_the_home_of_the_layer_is_not_written(tmp_path, monkeypatch):
    """Reading the registry does not write a thing in the home of the layer."""
    from rag_agent import compat, config

    home = tmp_path / "layer"
    monkeypatch.setenv("MSWEA_MODEL_HOME", str(home))

    roles = config.roles(compat.registry())

    assert roles.candidates is not None
    assert not home.exists()
