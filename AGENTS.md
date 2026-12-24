# The house of the agent

The agent is a library first: it is written to be taken away, and to be read.

## The rules

1. **The layer owns the models.** `src/rag_agent/compat.py` is the only module
   that imports `model-access`; `models.py` is only its name. Every other
   module talks to a model through `embed()`, `rerank()` and `complete()`, and
   every call answers with a `Usage` that says what it cost — `None` when the
   model has no price. A test writes a fake of its own.
2. **The agent names roles, not models.** It asks the registry for a model that
   embeds, one that reranks, one that chats. The user may pin one in
   `~/.rag-agent/settings.yaml`, and then the user wins.
3. **A secret is never read here.** The agent never opens a key. The layer finds
   it: the shell of the user, then `~/.model-access/.env`, then cc-switch.
4. **An empty field is not a value.** A model without a price has an unknown
   cost, not a cost of zero. Say "unknown".
5. **Every word exists in both languages.** `src/rag_agent/words.py` holds the
   words of the command, English and Chinese; the test asks for both.

## The commands

```bash
uv sync --locked --all-extras
uv run pytest tests/rag_agent -q
uv run ruff check src tests
uv run ruff format --check src tests
```

The tests do not touch the network. The fakes live in `tests/rag_agent/fakes.py`.
The extras are part of the gates: the readers of the pdf and of the office
documents are code of the agent, and the gates hold them.

## The shape of the code

- The docstring of a module says what the module is for, in one line.
- The docstring of a function says what it does, and why it does it that way.
- Comments say why, not what.
- English first: the words of the command have a Chinese beside them.

## The design

`DESIGN.md` (Chinese) is the plan of the agent: the modules, the storage, the
two stages of the search, and the risks that are not solved yet. Read it before
you change the shape of the thing.
