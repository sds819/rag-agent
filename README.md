# rag-agent

An agent that answers with the documents it has read.

It stands on the model layer — [`model-access`](https://github.com/sds819/model-access) —
and it does not do what the layer does: it does not find a key, it does not name a
provider, it does not call a vendor. It asks the layer for **a model of a role** —
one that embeds, one that reranks, one that chats — and it reads documents.

```bash
pip install rag-agent-lite
```

The distribution is `rag-agent-lite`, the import name is `rag_agent`.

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

## The deployment

Three pieces have to be in place before the agent can answer: the **package**, the
**registry of the layer** (the models of the roles), and the **keys of the layer**.

### 1. The package

The package is a normal Python distribution. A conda environment is a fine home
for it:

```bash
conda create -n rag-agent python=3.11     # once
conda activate rag-agent
cd /path/to/rag-agent
pip install -e .                            # the agent and the layer under it
pip install pytest ruff mypy pytest-cov    # the tools of the work: pip does not
                                            # read [dependency-groups]
```

`pip install -e .` puts `rag-agent` on the path of the environment. Check it:

```bash
rag-agent --help
pytest tests/rag_agent -q                   # the tests do not touch the network
```

With `uv` the same ground is covered by `uv sync --locked` and `uv run pytest
tests/rag_agent`; `uv` reads the dependency groups of the project, `pip` does
not.

### 2. The registry of the layer

The agent asks the layer for a model of a role, so the layer needs entries that
say what they do. The registry is `~/.model-access/settings.yaml`:

```yaml
models:
  chat:
    model_name: anthropic/MiniMax-M2.7
    api_base: https://api.nengpa.com/anthropic
    mode: chat
  embed:
    model_name: qwen3.7-text-embedding-flash
    api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
    mode: embedding
  rerank:
    model_name: qwen3.7-text-rerank
    api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
    mode: rerank
```

**No key goes in that file.** The layer finds the keys itself: the shell of the
user first, then `~/.model-access/.env`, and last the relay that cc-switch has
selected. The key of Qwen goes in that file of the layer, under the two names it
is known by:

```bash
# ~/.model-access/.env
OPENAI_API_KEY=sk-...
DASHSCOPE_API_KEY=sk-...
```

The embedding is asked in the OpenAI protocol and the rerank on the face of the
vendor, so the two names of the same key are both wanted.

The mode of an entry is what makes it a role: `mode: embedding`, `mode: rerank`,
`mode: vision`, and everything else chats. An entry without a mode chats.

The role `vision` is the one the layer does not know: the layer reads three
modes and drops the others, so the agent reads the file of the layer once more,
for that one field only. An entry with `mode: vision` is a model that looks at
a picture — the agent asks it with a picture in the message, and what it says
becomes words of the document.

The agent's own file, `~/.rag-agent/settings.yaml`, pins the roles when the
registry holds more than one of them:

```yaml
embedding: embed
rerank: rerank
chat: chat
vision: vision
```

Check what the agent sees:

```bash
rag-agent models        # every role, the entry of each, the price (or "unknown")
```

### 3. The embedding face

A model that embeds is needed to write the index — a vector is not optional. The
entry above points at the face of Qwen that speaks the OpenAI protocol, and the
layer speaks to it there.

A face on the machine of the user is the way out when the network is not there: a
local one serves the same face, and the layer speaks to it in the OpenAI protocol
as well.

```bash
ollama serve &
ollama pull nomic-embed-text
```

```yaml
  local:
    model_name: openai/nomic-embed-text
    api_base: http://127.0.0.1:11434/v1
    api_key: ollama
    mode: embedding
```

The face of the local one is at `http://127.0.0.1:11434/v1`, and the entry of the
registry points at it. **The face must be up before `ingest` runs.**

A rerank model may be missing: the agent then recalls by the vector alone and
says so in the answer.

### 4. Run it

```bash
rag-agent ingest eval/corpus                          # read the documents
rag-agent ask "what is the schema version?"           # answer a question
rag-agent --lang zh ask "存储的 schema 版本是几？"    # the same, in Chinese
rag-agent web --port 8787                             # the page, 127.0.0.1 only
```

The index lives in `~/.rag-agent/index.db` unless `--db` says otherwise.

The vectors of two models are not comparable, so a new embedding model means a
new collection: the old one is not overwritten, the new one is built beside it
and a setting says which one is in use. See [the blue-green](#the-blue-green).

```bash
rag-agent ingest eval/corpus --collection qwen --embedding embed
rag-agent config set collection qwen                  # the way back: config set collection default
```

Two things are normal and are not errors: a model with no price in the table of
litellm prints `Could not calculate cost for model ...` and the agent reports
the cost as **unknown** (the house rule: an empty field is not a value), and a
missing rerank model is said out loud in the answer.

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
- **lets the user pick the models**: the page shows the chat, the rerank and the
  embedding model of the registry of the layer, and the choice is written to the
  settings the command line reads too
- **is made of glass**: the page is a wall of colour behind a blurred panel, in
  the light of the system and in the dark
- **has three columns**: the history on the left, the talk in the middle, the
  models on the right; every past answer is read again with the words of it
- **says where every piece came from**: the address of the document, the
  relevance the reranker gave it and the confidence the two roads hold
  together — and a score that is not there is not shown as a zero
- **has a page of its own size**: 80% wide and one screen tall, and the screen
  never scrolls — every column scrolls on its own
- **has a page of the documents**: a file that is chosen, a text that is pasted
  or the path of a file of this machine — the original and the pieces it was
  cut into, side by side; and one button writes it into the index, and that
  button is the one that costs
- **offers only the documents it can read**: the picker of the page is told the
  kinds the agent reads — md, txt, pdf, doc, xls, ppt and the rest — and the
  list is written under it, so the border of the agent is visible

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
rag-agent reading                # measure the reading of the documents: offline, free
rag-agent reading --check        # the gate: the reading must be what the documents say
rag-agent config set judge NAME  # pin the model that judges the answers
rag-agent web                   # the page that asks, on 127.0.0.1:8787
rag-agent migrate --from old.db # bring an index of the old shape into a new one
rag-agent collections          # the collections of the index, and their models
```

`python -m rag_agent` is the same command. `--lang zh` speaks Chinese.
`--collection NAME` names the collection: a collection is bound to the model
that made its vectors, so two models never share one table.

## The page

The agent has a page of its own: a question, an answer, and the pieces behind
the answer.

```bash
rag-agent web                   # http://127.0.0.1:8787 — the default port
rag-agent --lang zh web         # the same page, in Chinese
rag-agent web --port 9000       # another port
rag-agent web --db other.db     # another index
rag-agent web --collection blue # another collection
```

The default port is **8787**, and it is said in the help of the command. When the
page of the agent is already up on that port, the command says where it is and
leaves with the code 0 — the user asked for the page and the page is there:

```bash
$ rag-agent web
the page is already at http://127.0.0.1:8787
```

When the port is held by something else, the agent says so in its own words and
leaves with the code 7, not with a stack of the library:

```bash
$ rag-agent web
the port 8787 is taken: something is already listening there (close it, or ask for another one with --port)
```

**One port speaks both languages.** The language of the page is the language of
the **request**, not of the process: a reader whose address is in China gets
the Chinese page, a reader from anywhere else gets the English one, and the
button in the head of the page says the other language — the choice of the
reader is kept by the browser and wins over the address.

```bash
rag-agent web --host 0.0.0.0        # the page for the world: anyone may ask it
```

The address of a reader is never sent away: the house holds the networks of
China itself (the table of the registry, taken on the day the file says), and
an address of this machine — or of IPv6, which the registry does not give out
by country — is **unknown**, not "not China": the page then speaks the
language it was started with, and **the page starts in Chinese** — the house
speaks Chinese to its own user — unless `--lang` says otherwise.

A page that is for the world is a page anyone may ask: the questions cost
what the models cost, and the names of the documents and the talks of the
user stand on it. The command says so when it starts.

The page is stopped in two ways, and both say the same sentence: with the
keyboard, in the terminal where the command runs, or with a signal from the
shell.

```bash
$ rag-agent web
the page is at http://127.0.0.1:8787
^C
the page is stopped
```

```bash
$ kill $(lsof -ti tcp:8787)     # the sentence is said in the terminal of the page
```

The page is served by the standard library: the agent carries no web framework.

What it shows:

- **the answer**, with the name of the piece every claim came from;
- **the check of every name**: a name that points at a piece of the library is
  said so, a name that points at nothing is marked as one;
- **the degradation**: "the pieces were only put in order by their rank, there
  is no rerank model in the registry" is said out loud, not hidden;
- **the road and the bill**: the route (one search, a loop, a refusal), the
  tokens, the latency, and the cost — **unknown** when the model has no price;
- **the documents of the index**, with the number of pieces of each;
- **the question before**, so that the user sees what the answer is about.

What it refuses, and how:

| face | the measure |
| --- | --- |
| the address | the server binds `127.0.0.1`; a `Host` that is not this machine is refused with 403 |
| another site | the form carries a token; a request without it is refused with 403 |
| a file | a body over 1 MB is refused with 413, and it is read and dropped, so that the client can tell a refusal from a failure |
| a crowd | at most four questions are answered at the same time; the others are told to wait — the models are the shared thing, and ten questions at once cost ten times one |
| the content | everything the page shows is escaped; the text of the documents is never executed |
| the index | the store is opened for the length of a request and closed after it |
| the keys | the page never shows a key |

The page has no state of its own: every question is asked against the index as
it is on the disk at that moment.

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

The documents that are read are markdown, text, rst, html, csv, and the office
documents — word, excel and powerpoint. A pdf needs the extra
`pip install 'rag-agent-lite[pdf]'`, the office needs
`pip install 'rag-agent-lite[office]'`, a scan needs
`pip install 'rag-agent-lite[scan]'` (the rasterizer of a page) and the program
`tesseract` of the machine (like LibreOffice, a program and not a dependency),
and a file of a kind the agent does not know is an error with its name in it —
never a silence.

The old formats of the office (`.doc`, `.ppt`) are read by LibreOffice: the
agent finds it, asks it to write the new format, and reads the result. A file
that cannot be read does not take the rest of the folder with it — it is named
at the end, with the reason.

A pdf is read by its **layout**: the words stand where the page says they
stand, and the agent puts the lines back into the paragraphs the page meant —
an indented line starts a paragraph, a bigger line is a title, and a paragraph
that a page break cut in half goes on on the next page. So the pieces of a pdf
begin at the head of a paragraph and carry the title of the chapter they came
from.

A picture has no words, and the agent cannot read what is inside it — but it
says that it is there, and where: `[image (page 12)]` for a pdf, `[image]` and
`[chart]` for the documents of the office. The letters of a chart are labels,
not paragraphs: they do not become pieces of their own.

Every page is judged before it is read, and then routed: a **scan** (almost no
words, and a picture that covers the page) goes to the OCR program, and a
**figure** inside a page of words goes to the role `vision` of the registry.

The scan is read: the page is drawn (the extra `rag-agent-lite[scan]` brings
the rasterizer), and the program `tesseract` of the machine reads the drawing
and says where every word stands — so the words of a scan go through the same
reader as the words of a page, and the paragraphs and the titles come out as
they do.

The program of the machine can be another one. The agent asks the program for
the words of a page and understands two tongues: the tongue of `tesseract` (the
words of a page come as a TSV) and the tongue of `paddleocr` (the lines of a
page come as a JSON). `paddleocr` is not a dependency of the agent — it is a
program of the machine, like `tesseract` — so the user installs it, pins it,
and the scans are read with it:

```bash
rag-agent config set ocr_program /path/to/paddleocr
```

PaddleOCR reads the Chinese pages better (a clean page: 0.999 against 0.976,
the truth being the text layer of the page itself) and it is slower (8 seconds
a page against 1.1), so the program of the machine stays `tesseract` and
Paddle stands in the door for the user who wants the Chinese scans read right.

The figure of a pdf is read too: the picture is taken out of the page and given
to the model that sees, and what that model says becomes a block of the
document — so what is inside a picture can be found by a search. A picture that
is read by a model is read by guessing, and the document says so. The pages
that could not be read are said too: which pages they are, and which tool
would read them.

The pictures of the office documents are read the same way: the picture is
taken out of the file (an office document is a zip, and the picture is a part
of its own), given to the model that sees, and what that model says becomes a
block of the document — `[image]: a bar chart of the revenue…`. The old `.doc`
and `.ppt` are read the same way: the office turns them into the new ones
first, and then their pictures are read.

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

## The release

A version goes to PyPI from a tag. The tag says which version it is, and the code
has to say the same one — the run stops before anything is built if the two
disagree, because a version that is not the one in the code is a version nobody
asked for.

```bash
# 1. the version of the code: src/rag_agent/version.py
#    VERSION = "0.6.5"
# 2. the tag
git tag v0.6.5 && git push origin v0.6.5
# 3. a release on GitHub with that tag: the workflow runs on it
```

The workflow is `.github/workflows/release.yml`: it builds the sdist and the wheel,
checks them with twine, and publishes them. It needs **no key**: PyPI trusts the
workflow by its name and by its repository, and hands out a token of its own that
lives for a few minutes.

The publisher is registered once, on the page of the project:
<https://pypi.org/project/rag-agent-lite/settings/publishing/> — and the four
fields of it must say exactly these things:

| field | the value |
| --- | --- |
| the project | `rag-agent-lite` (the page you are on) |
| the owner | `sds819` — the owner of the repository **on GitHub**, not the name of the account on PyPI |
| the repository | `rag-agent` |
| the workflow | `release.yml` — the **file** of the workflow, and nothing else |
| the environment | left empty: the workflow has no environment |

The workflow knows the file by that name, so a publisher that says anything else
— the display name of the workflow, the name of the PyPI account, a repository
with its owner in front of it — is a publisher that does not exist, and the
publish stops with `invalid-publisher`. Until the publisher is right, the
workflow runs and stops at the publish.

The versions that are already on PyPI have no tag of their own: what is
published cannot be taken back, and PyPI takes no second file of the same
name. The source commit is the record, and `CHANGELOG.md` writes down which
commit each of the eight versions came from.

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
