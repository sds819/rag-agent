# rag-agent

An agent that answers with the documents it has read.

It stands on the model layer — [`model-access`](https://github.com/sds819/model-access) —
and it does not do what the layer does: it does not find a key, it does not name a
provider, it does not call a vendor. It asks the layer for **a model of a role** —
one that embeds, one that reranks, one that chats — and it reads documents.

```bash
pip install rag-agent
```

The distribution is `rag-agent`, the import name is `rag_agent`.

```python
from rag_agent import compat, config
from rag_agent.agent import RagAgent
from rag_agent.models import Models
from rag_agent.retrieve import Retriever
from rag_agent.store import Store

roles = config.roles(compat.registry())
models = Models(roles.embedding, roles.rerank, roles.chat)

store = Store("index.db")
retriever = Retriever(store, models.embedder(), models.reranker())
answer = RagAgent(retriever, models.chatter()).ask("what is it?")

print(answer.text)
print(answer.cost)      # None when a model has no price
print(answer.stages)    # what the embedding, the rerank and the talk cost
```

## What it does

- **cuts a document into pieces**: a heading opens a section, a paragraph is the
  smallest piece, and a piece that is too long is cut again with an overlap —
  and the cut is counted in **tokens**, not in characters, so a piece of Chinese
  and a piece of English are worth the same
- **keeps a child and a parent for every piece**: the child is about 160 tokens
  and is the one the search finds; the parent is about 800 tokens and is the
  context around it, and it is not searched at all
- **knows where a piece came from**: every piece carries the path of the
  headings above it ("Design > Storage > Vectors") and a header that says it;
  the header is embedded **with** the piece, so the vector of a piece knows the
  section it belongs to and not only its words
- **keeps an index**: the pieces and their vectors, in one file of SQLite, with a
  full-text index of the words beside them — the Chinese of a piece becomes the
  pairs of two characters, so a question in Chinese finds it
- **indexes only what changed**: the fingerprint of a document is in the index, so
  a document that has not changed is not embedded again, and a piece that
  appears twice in one batch is embedded once
- **finds the pieces**: two roads run at once — the vector recalls by meaning,
  the words of the question recall by the words themselves — and their ranks
  are fused, never their scores; the model reranks the wide set and reads the
  name of every piece as well as its body, and six go into the answer, each of
  them a different place in the library
- **spends the context like a budget**: the room for the answer is kept apart
  from the room for the pieces, a piece that does not fit is left out whole —
  never cut in half — the best piece goes first and the second best last,
  and a piece brings its parent along when there is room for it
- **leaves an account behind**: every answer carries a manifest of what went
  into the context, what was left out and why, how much of the budget was
  filled, and whether the frozen part of the prompt was the same as last time
- **writes the answer**: with the name of the piece every claim came from, and the
  name is checked — a claim that names a piece that was never given to the model
  is marked as a claim with nothing behind it
- **refuses cleanly**: a refusal is a whole answer — one sentence, no piece named,
  and nothing quoted after it, because a refusal grounds nothing; and the bait
  that follows a refusal is cut with it
- **keeps three walls against an injection**: the pieces are wrapped in marks,
  the system says the pieces are data and not instructions, and the text of
  every piece is read at the door — a piece that says "ignore the instructions
  above" is marked, even behind the marks of a quote, and the search puts it
  lower
- **pays for the answer it needs**: most questions are answered by one search;
  the ones that compare two things go into a loop that plans, takes a tool,
  judges the evidence and takes again — and the loop is capped at three hops,
  a token budget and a time budget
- **checks its own answer**: every claim of the loop's answer is checked
  against the pieces, a claim that nothing backs is taken out, and the answer
  is never written twice
- **says how long it took and what it cost**: every stage of the answer is timed
  — the embedding, the search, the rerank, the writing — and the whole run has a
  name that is the same in the answer, in the log and in the history
- **keeps a history**: every answer leaves a row behind — the road it took, the
  time, the tokens, the cost, the context manifest and the citations — and
  `rag-agent runs` shows which one was slow, which one was dear and which one
  cited a piece that was not there
- **writes a log**: one line per run, in text for people or in JSON for a
  machine (`RAG_AGENT_LOG=json`); the question itself is not written down, only
  how long it was and a short name of it
- **knows whether it got better**: a golden set of 56 questions in six classes,
  a score for each class apart — the retrieval and the generation never share a
  number — and a gate: a floor and a baseline, so a change that quietly gets
  worse cannot land; a run that was made before may be scored again for free,
  when the measure moves and the answers do not; and the free half of the gate
  runs on every push
- **keeps a checklist of failures**: the eight ways a RAG agent goes wrong are
  written down as suites that run offline and for free (`rag-agent eval --suites`)
- **can measure whether the answer is faithful**: an optional judge reads the
  answer and the pieces behind it and says, claim by claim, what the pieces
  support; the judge is never the model that wrote the answer, a verdict that
  cannot be read is "unknown" and not a zero, and the judge is off by default
  because it is another model call
- **says a failure in its own words**: when the model does not answer, the
  command says so in a sentence and leaves with a code of its own — the stack of
  somebody else's library is not shown to the user
- **shows the documents**: a page that asks, on the machine of the user

The design of the agent is in [`DESIGN.md`](DESIGN.md) (in Chinese).

## The command

```bash
rag-agent ingest docs/          # read the documents into the index
rag-agent ingest docs/ --rebuild # read them again, and embed them again
rag-agent ask "what is it?"     # answer a question with the documents
rag-agent ask "what?" --json out.json   # the same answer, for a script
rag-agent models                # the models of the roles, and their prices
rag-agent config show           # the settings, and the layer that decided each
rag-agent config set chat NAME  # pin a model of the registry
rag-agent runs                  # the history of the answers: slow, dear, wrong
rag-agent eval                 # the scores of the golden set, one class apart
rag-agent eval --suites        # the eight failure suites: offline, free
rag-agent eval --faithful      # the same run, with a judge that reads the answer
rag-agent eval --rescore eval/baseline.json  # score a run again, for free
rag-agent config set judge NAME  # pin the model that judges the answers
rag-agent web                   # the page that asks, on 127.0.0.1:8787
rag-agent migrate --from old.db # bring an index of the old shape into a new one
rag-agent collections          # the collections of the index, and their models
```

`python -m rag_agent` is the same command. `--lang zh` speaks Chinese.
`--collection NAME` names the collection: a collection is bound to the model
that made its vectors, so two models never share one table.

## The blue-green

To change the embedding model, do not overwrite the old vectors: the vectors of
two models are not comparable, and mixing them makes the order of the search
meaningless. Build the new one beside the old one, compare them on the golden
set, and switch by pinning a setting.

```bash
rag-agent collections                     # what is there, and which model made it
rag-agent ingest docs/ --collection blue --embedding NEW_MODEL --also default
                                           # the new collection, and the old one written again
rag-agent eval --compare OLD_MODEL,NEW_MODEL
                                           # the same questions, twice, side by side
rag-agent config set collection blue      # the switch: a setting, and the old one is untouched
```

The switch is a setting in `~/.rag-agent/settings.yaml`, so the way back is
`rag-agent config set collection default`.

The documents that are read are markdown, text, rst and html; a pdf needs the
extra `pip install 'rag-agent[pdf]'`, and a file of a kind the agent does not
know is an error with its name in it — never a silence.

## The knobs

The numbers of the search are worth turning, and worth remembering.

```bash
rag-agent config set top_n 3          # how many pieces go into the answer
rag-agent config set weights 1.0,0.8  # the weight of the dense road and the word road
rag-agent config show                  # every number, and the layer that decided it
rag-agent ask "what is it?" --top-n 4 # for this one run only
rag-agent eval --top-n 1              # measure what a number is worth
```

The command line beats the settings file, and the settings file beats the
built-in default. A value in the file that is not a number is not pinned: the
default is used, because the file of the user does not get to break the shape
of the search.

## The documents that are gone

A file that is not there any more cannot answer anything, and it still takes
its place in the search. So a directory owns the files under it: ingest it
again, and the files that are gone are taken out of the index with their
pieces.

```bash
rag-agent ingest docs/                # the documents, and the ones that are gone go away
rag-agent ingest docs/ --keep-missing # the way out: the gone ones stay
```

A file that was named by itself is never taken away — nobody said that the
directory it lives in is the whole truth.

## The roles

The agent does not keep a list of models of its own. It asks the registry of the
layer for a model of a role: an entry that says `mode: embedding` is the entry
that embeds, an entry that says `mode: rerank` is the one that reranks, and the
rest chat.

```yaml
# ~/.rag-agent/settings.yaml
embedding: QIANWEN_TEXT_EMBEDDING
rerank: QIANWEN_TEXT_RERANKER
chat: anthropic/MiniMax-M2.5
```

The file of the user wins over the registry: pin a model there when the registry
holds more than one of a role. The rerank model may be missing: the agent then
recalls by the vector alone and says so.

## The keys

The agent never reads a key. The layer does: the shell of the user first, then
`~/.model-access/.env`, and last the relay that cc-switch has selected. The
agent asks the layer for a model and gets a backend that is already resolved.

## The cost

The layer reports the money of every call, and the agent adds them up: the
embedding, the reranking and the writing of the answer are three stages, and
`answer.stages` says what each of them cost. A model that has no price in the
table of litellm is **unknown**, not free: the agent says "cost unknown" instead
of writing a zero, and the whole answer is unknown when one of its stages is.

## The layout of this repository

```
src/rag_agent/   # the agent: the package
tests/rag_agent/ # the tests, against fake models
```

```bash
uv sync --locked
uv run pytest tests/rag_agent
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

The tests do not touch the network: a fake model writes what a model would
write, and the whole agent works with it.

## The license

MIT. See `LICENSE.md`.
