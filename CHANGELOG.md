# The changelog

The versions of the agent, and what each of them brought. The house style of
the commits is kept: `feat(agent)`, `fix(agent)`, `docs(agent)`.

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
