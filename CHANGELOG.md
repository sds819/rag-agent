# The changelog

The versions of the agent, and what each of them brought. The house style of
the commits is kept: `feat(agent)`, `fix(agent)`, `docs(agent)`.

## 0.4.0 — the name of a piece

The model that orders the pieces reads the name of a piece as well as its body,
and the scan of the third wall sees through the marks of Markdown.

- **The reranker reads the name.** A piece that says "the keys" in the name of
  its section was about keys to the embedding and to the model that writes the
  answer, and invisible to the model that orders the list. Measured on the
  golden set with the real models, the retrieval MRR of the injection class
  goes from 0.625 to 1.000, multi-hop from 0.875 to 0.938 and conflict from
  0.750 to 0.833; no class goes down.
- **A command behind a quote is a command.** The marks of Markdown (`> `, `-`,
  `#`) are not words, so the words behind them stand where a sentence may
  begin. An injection quoted in a document used to walk past the door.

## 0.3.0 — the knobs and the vanished documents

The numbers of the search can be turned, and remembered. A document whose file
is gone is taken out of the index.

- **The knobs**: `top_k`, `top_n`, `weights` and `mmr_lambda` are set with
  `config set`, shown with `config show`, and may be overridden for one run
  (`ask --top-n 3`, `eval --weights 1.0,0.8`). The command line beats the
  settings file, and the settings file beats the built-in default.
- **A number that is not a number is not pinned**: the default is used. The
  file of the user does not get to break the shape of the search.
- **`ingest` takes the vanished documents away.** A directory owns the files
  under it: ingest it again, and the files that are gone go with it. A file
  that was named by itself is never taken away, and `--keep-missing` keeps
  what the default would remove.

## 0.2.0 — the blue-green

The agent can hold more than one collection, and change its embedding model
without overwriting what it has.

- **`rag-agent collections`** lists the collections of the index, the model
  that made each of them, and which one is in use.
- **`ingest --embedding NAME`** builds a collection with a named model of the
  registry; **`ingest --also COLLECTION`** writes the same documents into
  another collection, each with its own model.
- **`eval --compare A,B`** asks the golden set with two models and prints the
  two tables and the difference between them, in points.
- **`config set collection NAME`** switches: it pins a setting, and the old
  collection is not touched.
- **The question is asked in the space of its collection.** `ask` and the page
  embed the question with the model that made the vectors of that collection,
  and refuse when the registry has no such model.
- A metric that is unknown on one side is unknown in the difference: unknown
  is not zero.

## 0.1.0 — the first house

The agent reads documents, answers with them, and says where every claim came
from.

### The library

- **The models belong to the layer.** `compat.py` is the only module that
  imports `model-access`; it hands the parameters of a model back unchanged,
  and adds what the layer does not have: a deadline, batches, and a price
  where the layer has none.
- **The agent names roles, not models.** `embedding`, `rerank`, `chat`. The
  user may pin one in `~/.rag-agent/settings.yaml`, and then the user wins.
- **The store is SQLite and nothing else.** The chunks, their vectors, the
  full-text index, the history of the runs.
- **The search is two roads and a fusion.** The vector road and the word road
  are fused by their ranks; the reranker of the layer reads the wide list.
- **The context is a room with a budget.** Six pieces, and the manifest says
  what went in and what was left out and why.
- **The answer is grounded.** Every claim names the piece it came from, and a
  claim that names nothing is taken out of the answer.

### The command

`rag-agent ingest`, `ask`, `models`, `web`, `migrate`, `runs`, `eval`,
`config`.

### The measures

- `eval/golden.yaml`: 56 questions in six classes, annotated by the section
  path and not by the name of a piece.
- `evaluate.py`: the metrics of the three layers — the retrieval, the context,
  and the generation — and the gates they must pass.
- `suites.py`: the eight ways a RAG agent goes wrong, free and offline.
- `eval/baseline.json`: the scores of the run, and the numbers that must not
  go under.

### The page

The standard library, on the machine of the user: a question, an answer, the
pieces behind it, and the cost of it.
