# The changelog

The versions of the agent, and what each of them brought. The house style of
the commits is kept: `feat(agent)`, `fix(agent)`, `docs(agent)`.

## 0.27.0 — the cut walks the tree, the ruler is in the house, one port speaks both languages

**0.27.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.27.0 came from.** The wheel and the sdist of 0.27.0 on PyPI were
  built from the commit `410a5fc`, by the workflow, on its tag — every file of
  the sdist and of the wheel is the copy of the file in that commit, byte for
  byte (53 files each). That tag was removed afterwards, so 0.27.0 has no tag
  of its own either.

This version carries **M79–M122**: the page, the cut, and the ruler of the
reading.

**The page** (M79–M107, M121). The citations are links now: the mark in the
answer opens the piece, the piece opens its neighbours and its section, and
the original file is served behind them. The talk reads forwards, the question
is a bubble on the left and the answer a bubble on the right, the documents of
a turn stand at its end as one line per book, and the answer comes out word
by word — the page is written while it is written. The documents page was
rebuilt around the reader: a document is read in the background, the progress
comes over a stream, the way in is one line, the write into the index happens
behind a mask with a bar of its own, only the parts that changed are swapped,
the messages stand in the middle of the screen, the list is paged, and a
document can be deleted — its pieces leave the index with it, and a link that
points at nothing is taken away by its name alone. And **one port speaks both
languages** now: the language is the language of the request (the reader's
button, then the reader's address, then the language the page was started
with), the page starts in Chinese, and the address of a reader never leaves
the machine — the house holds the networks of China itself.

**The cut** (M108–M114). The boundaries fall on sentences, the tokens are
counted by the encoding of the industry (`o200k_base` — the words of it live
in the layer, so the count needs no key and no network), the cut walks the
tree of the headings (a piece never crosses a heading), and the boundary
falls where the two sides share the least words — the free half of the
semantic cut. The parent of a piece is its section, and a parent that holds a
marked piece does not go into the answer: one injection in a file does not
cost the whole file its context. The size of a piece follows the level of its
heading, and the paragraphs of a document follow each other. The finger
print of the cut names all of this, so **the old collections are to be
rebuilt**: `rag-agent ingest ... --collection NAME --replace`.

**The ruler of the reading** (M115, M116, M120). The question "should a pdf
be read by a layout model" was answered by taste; now it is answered by
numbers. `eval/reading.yaml` says what each document has to look like after it
was read — the titles, the tables, the sentences that have to survive, the
letters, the paragraphs that may not end in the middle of a sentence — and
`rag-agent reading --golden ... --corpus ... --check` measures any reader
under one ruler: the house's own, or the markdown of another program. The CI
runs it on every change. The paragraph is the layout and the sentence
together, and the golden of a scan says the truth (the words of the book, not
the mistakes of the OCR program).

**The other readers** (M117–M119, M122). Docling, MinerU and Marker were
measured under the same ruler: the best of them is five hundred times slower
and none of them reads better — **they do not enter the core**. The two OCR
programs were measured too: PaddleOCR reads the Chinese pages better (0.976 →
0.999) and is seven times slower, so the core stays tesseract and Paddle is
pinned at the door — the agent asks the program in the way it speaks (the TSV
of tesseract, the json of paddle), and the one that answers is the one that
reads. And the online reader was measured last: **MinerU's official API** wins
one sentence of the scanned book (the door's Paddle wins it too), loses the
two vector books, is slow, metered and will not take a book of 204 pages — so
it does not enter the core either.

## 0.26.0 — the page is two columns: the rail and the talk

**0.26.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.26.0 came from.** The wheel and the sdist of 0.26.0 on PyPI were
  built from the commit `56f82ab`, by the workflow, on its tag — every file of
  the sdist and of the wheel is the copy of the file in that commit, byte for
  byte (49 files each). That tag was removed afterwards, so 0.26.0 has no tag
  of its own either.

The page was three columns, and the user said it felt like a mess. It was:
the same fact was said over and over — the name of the model in the choice and
again in the note, "the price is unknown" once for every role, and five facts
in every line of the history; and the answer that had just been given was at
the bottom of the scroll, below the fold. The page is now **two columns**: the
**rail** of the state on the left (the history, the models, the documents, the
state) and the **talk** on the right. The history is one line per answer — the
question and the time, with the facts in the title; the documents and the
pieces behind an answer are named, not pathed; and the answer that was just
given is the first thing of the talk.

Two holes came out of it. **A page in Chinese could not save the models it
chose**: the roles were named in the language of the page, and the form sent
the words to the server, which knows only `chat`, `rerank` and `embedding`.
And **the line of the cost of an answer was never an element of its own** — it
was a piece of bare text, and the style of it had never come to it.

## 0.25.0 — the OCR program is found where the machine keeps it

**0.25.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.25.0 came from.** The wheel and the sdist of 0.25.0 on PyPI were
  built from the commit `dd83e51`, by the workflow, on its tag — every file of
  the sdist and of the wheel is the copy of the file in that commit, byte for
  byte. That tag was removed afterwards, so 0.25.0 has no tag of its own
  either.

A scanned book of 189 pages lost every word of it: the notice said the OCR
program was not on the path of the machine, and the program **was** on the
machine — in the `bin` of its environments, where the agent did not look. The
program is now looked for in three places: the path the user pinned
(`rag-agent config set ocr_program PATH`), the path of the process, and the
`bin` of the environment the agent runs in and of the environment that one was
made in. It is called by the path it was found at, and the notice now says
where it looked.

## 0.24.0 — the documents of the collection, for the client

**0.24.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.24.0 came from.** The wheel and the sdist of 0.24.0 on PyPI were
  built from the commit `5cdf26c`, by the workflow, on its tag — every file of
  the sdist and of the wheel is the copy of the file in that commit, byte for
  byte. That tag was removed afterwards, so 0.24.0 has no tag of its own
  either.

The tool surface could search and could read one piece; now it can also give
the client the documents themselves: `resources/list` names every document of
the collection and `resources/read` gives the words of one. The name of a
resource is `rag://collection/document`, quoted, because the name of a file may
hold anything — a Chinese name, a slash — and the quoted name is the name
again. A resource of another collection is not ours.

**What was measured before deciding what not to build** (the numbers are in
`DESIGN.md` §15): the recall of the golden set is **1.000 in every category**,
so HyDE has no recall to buy; the mean reciprocal rank is **0.968**, so the
ranking has four points left; the layer gives one vector per text, so a late
interaction index would be ours to hold and to search — for four points.

## 0.23.1 — the tools of a collection whose model is not known

**0.23.1 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.23.1 came from.** The wheel and the sdist of 0.23.1 on PyPI were
  built from the commit `b054081`, by the workflow, on its tag — every file of
  the sdist and of the wheel is the copy of the file in that commit, byte for
  byte. That tag was removed afterwards, so 0.23.1 has no tag of its own
  either.

The server of the tool surface asked in the space of the model of the
collection, whatever the registry said: a collection whose model the registry
does not know any more would have answered with the wrong pieces. Now the
server says the model is not known and serves nothing — the same rule the
question of the command line follows.

## 0.23.0 — the mirror of a collection, the tool surface, and the old object

**0.23.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.23.0 came from.** The wheel and the sdist of 0.23.0 on PyPI were
  built from the commit `f65e30d`, by the workflow, on its tag — every file of
  the sdist and of the wheel is the copy of the file in that commit, byte for
  byte. That tag was removed afterwards, so 0.23.0 has no tag of its own
  either.

Three things came in this version.

- **The mirror of a collection.** `rag-agent mirror green --collection blue`
  makes two collections mirrors of each other: every document that comes
  later goes into both, read once and cut once, and each collection embeds
  with its own model. The queue is the difference between the two
  collections, and the difference is on the disk: the program may die and the
  queue is still there.
- **The tool surface.** The three tools of the agent — search, lookup,
  section — are spoken to another client with the Model Context Protocol:
  JSON-RPC over the standard input and the standard output, one object per
  line, with no new dependency. Every answer says what it cost.
- **The old object a document carries.** An object that a document embeds
  the old way (`word/embeddings/oleObject1.bin`) is a compound file: a small
  file system in a file. The agent reads it itself — the header, the table
  of the chains, the directory, the table of the little sectors — and the
  name of the object says what it is.

## 0.22.0 — the body of a document is the text that takes the most room

**0.22.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.22.0 came from.** The wheel and the sdist of 0.22.0 on PyPI were
  built from the commit `cfacc53`, by the workflow, on its tag — every file of
  the sdist and of the wheel is the copy of the file in that commit, byte for
  byte. That tag was removed afterwards, so 0.22.0 has no tag of its own
  either.

The body of a document was the size most of its lines were. An appendix
written in a small font has more lines than the text of the document, and
more words, and it took the body away from the text: the text of the ReAct
paper was read as seventy eight headings, one for every line of it.

- **A line takes the room of its letters.** The room of a line is the area of
  its letters: the size of the line squared, times the length of the line.
  The text of the paper takes four million, the appendix two million, and
  the text is the body.
- **A title takes no room.** The text of a page is the size most of the
  lines of the page are, so the room of a size is counted only on the pages
  where that size is the text of the page. On a page with one line of text
  and a big title, the title is not the text of the page, so it is not
  counted, and the body is the text: a title of a chapter stays a title.
- **The words do not move, except the paper's.** The sha256 of the other four
  books of the corpus are the same as they were. The paper's moves on
  purpose, and its headings go from seventy eight to fourteen: the authors
  and their addresses are not titles any more.

## 0.21.0 — the fonts of a document are read once

**0.21.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.21.0 came from.** The wheel and the sdist of 0.21.0 on PyPI were
  built from the commit `352067d`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.21.0 has no tag of its own either.

pypdf rebuilds the fonts of a page when it reads the page. A book of four
fonts had its four fonts built four hundred and twenty three times, and
that was two seconds and a half of the seven seconds and a half the book
takes to read. Now the reader lends pypdf the faces it has already read,
while it reads the pages, and it puts pypdf's house back as it was when it
is done.

- **The book of curves is read in less time still.** The book of 《段永平传》
  is read in 7.7 seconds and is now read in 5.3. The book of 《投资的本质》
  is read in 4.7 seconds and is now read in 2.9.
- **The words do not move.** The five sha256 of the corpus are the same as
  they were: the face of a font is a book of its letters, and the same font
  always has the same book.
- **The house of pypdf is put back.** The patch is in place only while the
  pages are read. The test watches the house: it must be as it was when the
  reader is done.
- **The walls that are left.** The scanned books are now the wall, and they
  are all OCR: the 79 pages of the comic take 125 seconds of wall time and
  494 seconds of program time in the OCR, and the 119 pages of 《醒与悟》
  take 57 seconds of wall time and 227 seconds of program time in it.

## 0.20.0 — the stream of a page, read by the agent

**0.20.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.20.0 came from.** The wheel and the sdist of 0.20.0 on PyPI were
  built from the commit `96174b4`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.20.0 has no tag of its own either.

The stream of a page is opened by the agent now, not only by pypdf. pypdf
opens it one token at a time — sixteen million times for a book whose
letters are curves — and the agent opens it one operation at a time, and
keeps only the operations it was asked for. Nine tenths of the bytes of
such a book are the numbers of the lines that draw its letters, and nine
tenths of its operations are curves: nobody reads them, so they are not
made.

- **The book of curves is read in less than half the time.** The book of
  《段永平传》 — 194 pages, 128.7 megabytes of stream — is read in 17.1
  seconds and is now read in 7.6. The tokenizer itself is 11.1 seconds
  and is now 3.3: three and a half times faster. A book of plain text is
  read in the same time as before (4.7 seconds, 4.6).
- **The words do not move.** The operands are made in the shape pypdf
  knows — the same FloatObject, the same NameObject, the same
  ByteStringObject — so the words of a page are the words they were. All
  627 pages of the five books of the corpus were compared, operation for
  operation and operand for operand: the same, every page.
- **A stream the agent does not know is not the agent's.** An inline
  image, a dictionary, a string that is not closed: the agent says so and
  the page is read by pypdf, as it was read before.
- **The other ways were measured.** One match per operation instead of
  one per token: 0.107 seconds for five megabytes, where pypdf needs
  5.2. The curves are read in a second pass, and in the corpus that pass
  costs 43 bytes. The paper of arXiv is 0.02 seconds slower: its lines are
  arrays, and the words inside an array are still read by pypdf.

## 0.19.0 — the dots of a page are the user's

**0.19.0 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.19.0 came from.** The wheel and the sdist of 0.19.0 on PyPI were
  built from the commit `778b7d2`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.19.0 has no tag of its own either.


A page of a picture is drawn, and the dots of the drawing are the money:
the program of the machine reads the dots and nothing else. The dots were
always three hundred, and now the user may say another number — and is
told, in words, what a smaller picture costs.

- **The dpi is a number the user may pin.** `rag-agent config set ocr_dpi
  200` — the same shape as the numbers of the search. The default is three
  hundred, and the words of a book are the words they were.
- **The command says what fewer dots cost.** A page drawn with fewer dots
  has fewer words, and the small letters are the first to go: on a book of
  drawings, half the words are gone.
- **The other ways were measured, and none of them was taken.** A picture
  in the format PPM is read by the program four and a half times slower and
  a third of the words are lost. A picture in grey is a quarter faster, but
  on a scanned book only four words in five are the same — whole sentences
  are gone. A picture written by the agent itself takes fifty-seven seconds
  a page. Another way of reading the layout reads the drawings as words.
  Another engine of the program reads nothing at all. Eight pages at a time
  are three per cent faster than four.

## 0.18.1 — the same book in every room

**0.18.1 is published.** The version is numbered, the work is committed and
the wheel is on PyPI.

- **Where 0.18.1 came from.** The wheel and the sdist of 0.18.1 on PyPI were
  built from the commit `0132644`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.18.1 has no tag of its own either.

- **The extra of the pdf holds the reader to one line.** The words of a page
  are not the same words under pypdf 6.x and under pypdf 7.x: an
  environment that was installed long ago and an environment of today read
  the same book and put two different books into the index — and nothing
  said so. The extra of the pdf now asks for `pypdf>=7.4,<8`, and the
  three rooms of this machine read the book of curves and the book of
  pictures the same way, to the byte.

## 0.18.0 — the stream of a page, once

The words of a page and the drawings of a page share one parsing of the
stream of the page, and the walk of the drawings does not keep every
operation of it. A book whose letters are curves has a hundred and
twenty-eight megabytes of stream for a hundred and ninety-four pages,
and it was parsed twice over and walked with four million triples in
memory. It is read in half the time now, and its words are the same
words, to the byte.

**0.18.0 is published.** The version is numbered, the work is committed and the
wheel is on PyPI.

- **Where 0.18.0 came from.** The wheel and the sdist of 0.18.0 on PyPI were
  built from the commit `faaea95`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.18.0 has no tag of its own either: what is
  published cannot be taken back, and PyPI takes no second file of the same
  name.

## 0.17.0 — the charts, the drawings, and the work that is shared

Ten things that were written down as not done are done: the compression of
a talk has a model of its own, the loader is a list of readers that the user
may add to, the pictures of a markdown and of an html file are read, the charts
of a word and of a powerpoint have their numbers and their shape, the talk of
the command line has a session, the two runs of a comparison share their work,
the two collections of one ingest share the reading and the cut, a drawing
of the old office is drawn before the model looks at it, the later documents
go into the other collection too, and the drawings of a pdf are found and
seen.

And then the readers of the documents were read from the top to the bottom
once more, and the places where a word of the document could be lost
silently were found and mended: the words around the words of a word
document, the words of a text box, the cells that are merged, the tables in
a cell, the groups of a slide, the numbers of a formula, the old sheets of
the office, and the two columns of a page.

- **The compression has a model of its own.** The compression is a job: it
  folds the older turns of a talk into its state, and that need not be the
  model that writes the answer. The user pins one with `config set compress
  NAME`, and the user wins. Nobody pins one, and the model that writes the
  answer does the work, as it always did — the role costs nothing extra.
- **A name that is not there is said so.** A compressor that the registry of
  the layer does not have is refused, in words: the agent does not reach for
  another model, and it does not guess.
- **The account of the run names the compressor.** The state of the talk is
  written by a model, and the manifest says which one.
- **The loader is a list of readers.** Each reader says which suffixes are
  its own and how to read them, and the agent asks the list which reader
  reads this file. A family of files the agent does not know is a family the
  user may add with `loader.register()`; a reader that is added reads the
  suffixes it claims, even the ones another reader read before. The picker
  of the browser and the kinds of the files follow the list, so there is one
  place to look and one place to change.
- **A reader that leaves is a reader that is gone.** `loader.unregister()`
  takes it out, and the reader that was there reads its files again.
- **The pictures of a markdown and of an html file are read too.** A
  markdown points at its pictures (`![a picture](a.png)`) and an html points
  at them (`<img src="a.png">`): the agent finds the file, asks the model
  that sees, and what it says stands where the picture stood. Before this,
  the markdown kept the words of the picture as they were and the html
  dropped the picture without a word.
- **One place asks about a picture.** The office figures and the pictures of
  a document go through the same door, and it answers with the words, the
  money and the reason.
- **A document does not get to send the files of the machine to a model.** A
  picture is read inside the folder the user gave, and a path that points
  outside of it is refused.
- **A picture that could not be read keeps its mark.** The mark stays where
  the picture was, and the reason — no picture, no model, no answer, too
  small — is said at the end of the ingest, like every other thing that was
  not read.

- **The charts of a word and of a powerpoint have their numbers and their
  shape.** A chart in a docx or a pptx is another small file in the zip
  (`word/charts/chart1.xml`), and it says where its numbers are and what
  shape it has. The agent reads the numbers — the copy the file keeps of
  them, or the cells it points at — and says the shape: bars, or a line, or
  a pie, and whether the numbers rise all the way, fall all the way, or rise
  and fall. Before this, the chart of a word kept its mark and nothing else.
- **The talk of the command line has a session.** `rag-agent talk --session
  NAME` gives the conversation a name: it reads the talk of that session
  back, goes on with it, and writes it down again. A talk without a session
  is not written down: it has no name, and so it has no next talk.
- **The two runs of a comparison share the work.** `eval --compare` runs the
  golden set twice; the two runs read the corpus once and cut it once, and
  the embedding of a model is done once — the cache of the embeddings is
  keyed by the model and the hash of the content, so the same model is not
  asked to embed the same words twice. The questions are still asked twice:
  the answers are not the same.
- **The two collections of one ingest share the reading and the cut.**
  `--also` writes the same documents into a second collection; the files are
  read once and the pieces are cut once, and the two collections embed them
  in their own spaces. What is saved is the work of reading and cutting —
  the vectors are not shared, because the vectors of two models are not
  comparable.
- **A drawing of the old office is drawn before the model looks at it.** An
  emf or a wmf is a list of lines and curves, not dots: no model can look at
  it. The office of the machine — the same LibreOffice that opens the old
  formats — draws it on a page, and the white around the drawing is cut
  away, because a model that is asked about a mostly white page sees
  nothing. The picture that comes out is asked about like any other.
- **A machine without an office says so.** The vector picture is not read,
  and the reason says that the office of the machine is not there — the same
  way the agent says that the OCR program is not there.

- **The notices of a document are said once.** The documents are read outside
  the indexer now, so that two collections may share the reading, and the
  notices of the documents were said twice: once by the reading and once by
  the writing. A page that was read once is now said once.
- **A drawing that the office could not draw has its own reason.** The office
  of the machine being there and the office of the machine failing to draw
  this picture are two different things: the first is a machine without an
  office, the second is a picture that could not be taken out of the
  document.
- **The two runs of a comparison share the reading too.** The corpus of the
  two runs is read once and cut once, not once per run: the design said so
  before the code did.
- **A model is not compared with itself.** Two names that are one name are a
  comparison of a run with itself, and the command says so instead of
  running it.
- **The writing says what it cost.** Writing into the index asks the
  embedding model, and a document with a picture asks the model that sees:
  the command says the money and the tokens at the end of the ingest. A
  model without a price has an unknown cost, and that is what is said.
- **The measurement says what it cost too.** The eval asks the real models,
  and it says the money and the tokens of the answers and of the judge. The
  rescore asks nobody, so it says no money: that run was run before.

- **The talk of the page and the talk of the command line are one talk.** The
  name of the session is in the head of the page, so it can be taken away:
  `rag-agent talk --session NAME` goes on with the talk the page is having.
  The page takes a name of its own with `?session=NAME`, and the two write
  into the same table. The name is not a lock: whoever knows the name has the
  talk.
- **The notes of a slide are read, and a test says so.** The notes of a
  slide were words of the document all along, and nothing was watching.

- **The later documents go into the other collection too.** `rag-agent sync
  --from blue --collection green` brings the second collection up to date: the
  documents of the first that the second does not have are read from the disk
  and written into it. A document that is there already — the same words —
  is not read again, and not embedded again. The second collection keeps the
  model its vectors were made with: the vectors of two models are not
  comparable, and a sync that mixed them would be a lie.
- **A collection is not synced with itself.** The command says so instead of
  writing the collection into itself, and it says so when the collection it
  would read from is not in the index.

- **The drawings of a pdf are found and seen.** A chart drawn as curves, and
  a page of a book whose letters are curves, have no bytes of their own: the
  reader cannot take them out of the page like a picture. But the stream of
  the page says where every curve stands — the points of it, and the matrix
  it is drawn under — so the drawing of the page is found and marked, and the
  model that sees is asked about it. The page is drawn for the model: a
  drawing has no picture of its own, so the page it stands on is the picture.
  Before this, the vector drawings of a pdf had no mark at all.
- **A page of words is not a drawing.** The lines of a table and the letters
  of a book are curves too, so the drawing of a page is only looked at when
  the page is not a page of words. The money of a call is not spent on every
  page that has a line in it.
- **A reason is said when the drawing cannot be seen.** The rasterizer of the
  machine is not there, the model does not answer, the picture is too small:
  the reason is said, like every other thing that was not read.

- **The words around the words are read too.** A word document keeps its
  header, its footer, its footnotes, its endnotes and the remarks in its
  margins in parts of the file of their own — the way the chart of it is —
  and they are words of the document. They are read, and they come last: they
  are not part of the flow of the body.
- **The words of a text box are words.** A text box is a shape, and the words
  are in the shape, not in the paragraphs of the body.
- **A merged cell is written once.** It is one cell, and the office gives it
  back once for every column it covers.
- **The tables in a cell are read with the cell.** The words of a table inside
  a cell are the words of the cell that holds it.
- **A slide show with macros is a slide show.** A `.pptm` is read like a
  `.pptx`: it is the same thing with a different name.

- **The number of a formula is read with the formula.** A cell that says
  `=SUM(A1:A2)` says a number too — the number the file keeps of the last
  time somebody opened it — and the number is the thing a reader looks for:
  `42 (=SUM(A1:A2))`. The number first, the formula in brackets. A file that
  a program wrote has no number, and then the formula stands alone.
- **The old sheet goes through the office.** An `.xls` is opened by the office
  of the machine and read as the new format, so the pictures and the charts
  of an old sheet are read too. A machine without the office reads the rows
  all the same.

- **The two columns of a page are two rivers of words.** The words of a page
  that stand in two places — the margin of the left column and the margin of
  the right one — were joined into one line, so a page of two columns read as
  one long sentence. The river has to be wide, the words on both sides have
  to stand on the same lines, and the words may stand in no other places: a
  table has words in more places than two, and an indented block stands on
  few lines. The left column is read first, and then the right one.
- **An indent is measured against its own column.** The words of the right
  column are indented against the margin of the right column, not against the
  margin of the page.

- **The shapes of a group are the shapes of the slide.** A group is a shape
  of shapes, and the words in it are the words of the slide. Before this, the
  words of a group were lost without a word.

- **The remarks of a cell are read.** A sheet can hold a note on a cell
  (`xl/comments1.xml`), and the note says what the number means. Before this,
  the note was lost without a word.
- **The formulas of a word document have their words.** The formulas
  (`m:oMath`) are read like the paragraphs around them: the words of the
  formula are the words of the document.
- **The diagrams of a slide have their words.** A SmartArt is a drawing with
  words in it (`ppt/diagrams/data1.xml`), and the words are read.
- **The pictures inside a form of a pdf are found.** A form is a page of its
  own inside the page, and a picture in the form is a picture of the page.
- **The numbers of the lists of a word document are read.** The `1.` of a
  numbered list and the `（一）` of a chinese one are words of the document:
  before this, they were lost, and a list read as a heap of sentences.
- **The words that are not in the runs are read.** The words of an inserted
  passage and of a field (`w:ins`, `w:fldSimple`) are words of the document.
- **The words of a content control are read.** A control (`w:sdt`) holds
  words, and the words are the document's.
- **The rule of a cell is read.** A sheet says what may be written in a
  cell (`dataValidation`): the values that are allowed, and the words the
  writer left for the person who writes it wrong.
- **The words of an embedded object are read.** An object embedded in a
  slide (`ppt/embeddings/…`) is a file of its own: an embedded sheet is
  read as a sheet, an embedded document as a document. The chart of a
  slide is often such an object, and the numbers of the chart live in
  it.
- **The table of a pdf is a table.** The tables of a pdf were read row by row,
  and a row of a table says nothing about the table. Now the cells are found
  by the spaces between them, the columns by the rows that stand in the same
  places, and the table is said as a grid of markdown — and the chunker keeps
  it whole, because a table cut in half says nothing.
- **A citation in a cell does not lose the row.** The cells of a row that do
  not fit the shape of the table are split by the columns of the table, and
  the head of a table that is written in two lines is one head.
- **The narrow cells of a table are cells.** The space between two numbers
  of a table of numbers is narrower than two letters, and the rule that asks
  for a wide space did not see it: the head of the table of a statement had
  eleven cells and its rows had ten, and the two cells of the head stood in
  one. The rule that sees them is the seam: a narrow space that stands in
  the same place again and again — in more than half of the rows — is the
  seam of two columns. A seam is wider than a letter (the words of a label
  stand closer than that) and has words on both sides (a cell has words in
  it). The statement of a broker reads its trades as eleven columns now.
- **A file the document carries is a document too.** A pdf put into a slide
  was dropped: the office only knew how to read the office kinds of an
  embedded object. Now the kind of the object is asked of the file that
  holds it, and a pdf is read by the reader of pdfs — the pictures in it
  are seen by the model that sees, and what that costs is the cost of the
  document that carries it.
- **The files a word document and a sheet carry are read too.** The office
  looked for the embedded files in the slides only. Now it looks where the
  relationships of the file point: `word/embeddings/…` and `xl/embeddings/…`
  are files of their own, and the reader of their kind reads them.
- **A file that could not be read is said.** An embedded object that nobody
  can read is not a silence: the notice of the document says how many there
  were and why. The command no longer says "not read: 0 pages" when there
  are no pages to count.
- **A pdf may carry files of its own.** The attachments of a pdf are files in
  the file of the pdf, and their words were lost in silence. Now an
  attachment that is a pdf is read by the reader of pdfs — its words are the
  words of the document that carries it — and an attachment that is not one
  is said in the notices of the document.
- **The notes of a page are words of the document.** What a person wrote on
  the side of a page is read now, and it is said apart from the words of the
  pages.
- **The value of a form is a word of the document.** The page shows the
  picture of a field, and that picture is drawn by the program that opens the
  pdf; the value itself stands in the file of the form. It is read now, and a
  value the page already says is not said twice. The state of a box is not a
  word: nobody wrote "off" in it.
- **A code that is not a letter is not a word.** A font of characters says
  which of its characters is drawn, and nothing more. When it does not say
  what those characters are, the codes are not words: they are left out, and
  the document says how many words are missing. Wrong words are worse than
  missing ones.
- **The name of a file is read in the language it was sent.** A browser sends
  the name of a file in UTF-8, and the standard library reads a header as
  ASCII: the letters of another language come back as escapes, and the safe
  name of the file is left with no letters at all. The name of a document in
  Chinese was saved as `.pdf` — a name with no kind, a document that could
  not be read. The name is now read as it was sent, and the parse button
  reads the document.
- **The kind of a file is the kind its name says.** `.pdf` is a pdf, and not a
  file without a kind: the standard library calls it a hidden file, the user
  calls it a pdf. The kind is what is after the last dot of the name, and
  the safe name keeps the dot that says it.
- **A document that was brought is found by the name it has.** The page looks
  for the name it carries in its links on the disk first: the documents that
  were brought before the agent learned to keep the names of the user are
  still there, under the name they were given.
- **The curves of a form are the curves of the page.** A chart that a
  program put into a form (a Form XObject) was invisible: the reader looked
  for the curves of the page in the page itself, and the chart of the
  arXiv paper — five charts, 2108 curves — was not there. Now the curves of
  a form are the curves of the page, the page is drawn, and the model that
  sees is asked about the page. The words of the page standing inside that
  form are the words of the page — the letters of a book that is drawn and
  not typed are curves too — and then it is not a drawing.
- **The words of a form stand where the form puts them.** The reader of the
  layer starts a form from the identity matrix and loses two matrices: the
  one of the form and the one of the page at the place the form is drawn. The
  words of a form stood in the wrong place — on page 7 of the paper they
  stood 70 points to the left of where they stand — and a page read in the
  wrong place is a page read in the wrong order.
- **A label is the size it stands at.** The font of a chart may be a big
  one, and the chart may be shrunk into its place: the labels of the charts
  of the paper are written with a font of 24 points and stand 8.9 points
  tall on the page. What the reader compares is what stands on the page, so
  the labels of a chart are labels and not titles — and, as the design says,
  they do not stand alone as blocks of their own.
- **The words of a drawing do not decide the body of the page.** The body is
  the size most of the lines are, and the lines of a chart are small: a page
  of labels is not a page of small words.
- **A page that was empty is named.** The pages of a book that is vectorized
  — the letters of it are drawn, and not typed — were silent: no words, and
  no notice either. The reader sees the curves of them now, and says that
  those pages are scans: the words are in the picture, and the OCR program
  is not here to read them.
- **The page takes the books of the user.** A document may bring 64 MiB
  (was 16 MiB): a book of a hundred pages of pictures is 42 MB, and it is
  the file of the user, not a trespass. The body that is too big is read to
  the end before it is refused (the drain is 256 MiB, bigger than the
  limit), so the browser gets the answer instead of a broken connection.
- **A refusal is a sentence.** A body that is too big is answered with the
  words of the page — in the language of the user — and not with the
  machine's `too large`.
- **The page does not fall over.** A reader that breaks is a document that
  was not read: the page says what happened and stays a page. The user
  brought a file; the file must not take the page down with it.

- **The parse says where it is.** A book of forty-two megabytes takes a
  minute to read, and the minute used to be a blank screen: the answer came
  all at once, at the end. The page is now written in pieces — the head of it
  at once, a line of progress while the document is read, and the document
  at the end — and only the newest line of progress is seen, so the page does
  not change its shape under the one who waits. The command says it too, on
  the error output, so that the answer of the command stays on the standard
  output.
- **The reader says how far it is.** The reader of a pdf says which page it
  is on, and a reader that cannot count its pages says that it is reading:
  the number of the pages is not known, and not known is not zero. A reader
  the user added is read the way it always was.
- **The scan counts as the page.** The words of a scanned page are read by
  the OCR program, and that is the slow part of a book of pictures — so it
  happens with the page, and the page is read when both are done.

- **The writing into the index says where it is too.** The button of the
  page re-reads the document and then asks the model for the pieces, and
  that is slower than the parse: the answer used to come all at once, at
  the end. The page says the page it is on while the document is read, and
  says how many pieces the model was asked for after that: the texts that
  are asked of the model are the money, and the one who waits wants to know
  that it is being spent and not lost.
- **A file that cannot be written into the index does not take the page
  down.** The page says what happened to it, in words, and the page stays
  a page.

- **The OCR program is looked for before the page is drawn.** A page that
  is drawn for a program that is not there buys nothing: a picture of a
  page at three hundred dots an inch takes two thirds of a second, and a
  book of forty-two megabytes is drawn a page at a time. The program is
  not on the path of the machine: the book of the user is read in a
  fiftieth of the time, and the page says the same thing it said before.
- **The document is not read twice.** The page reads a document to show
  its words, and the user then writes it into the index: the words of the
  first reading are kept, and the document is not read again for the
  index. A file that has changed since the parse is read again — its
  words are not the words that were read.
- **The model is asked for a few groups at once.** The waiting for the
  vectors of the pieces is the model and the network, and not the machine:
  four groups in the air at once are two and a half times as fast, and the
  money is the same money.

- **The pages of a book are read at the same time.** The words of a page
  are read in order, one page after the other — the order of the words is
  the order of the document — but the OCR program is asked of a few pages
  at once: the pages of a book do not wait for each other. A book of
  pictures is read in two fifths of the time it took, and the words are
  the same words.
- **The stream of a page is read once.** The text of a page is taken from
  the reading that already happened: the library assembles the lines of a
  page as it gives the words, and the page was read a second time only to
  get them again. A book whose letters are curves has a very big stream —
  a hundred and twenty-eight megabytes for a hundred and ninety-four
  pages — and it is read a third of the time faster now.
- **The stream of a page is parsed once, and walked once.** The words of a
  page and the drawings of a page share one parsing of the stream: the
  stream is lent to the page while the words are read, and given back
  afterwards. A book whose letters are curves has a very big stream — a
  hundred and twenty-eight megabytes for a hundred and ninety-four pages —
  and it was parsed twice over: once for the words and once for the
  drawings. The walk of the drawings does not keep every operation either:
  four million triples are four million objects to carry and to look after,
  and the reader wants the pictures, the forms and the curves — and nothing
  else. The book of curves is read in half the time now, and its words are
  the same words, to the byte.

**0.17.0 is published.** The version is numbered, the work is committed and the
wheel is on PyPI.

- **Where 0.17.0 came from.** The wheel and the sdist of 0.17.0 on PyPI were
  built from the commit `1ba4f87`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.17.0 has no tag of its own either: what is
  published cannot be taken back, and PyPI takes no second file of the same
  name.

## 0.16.0 — the page has a talk

The page asked a question and forgot it. Now the questions of a browser are a
conversation: the second one knows the first, and the conversation is written
down, so that it outlives the process that had it.

- **The talk is written down.** The index holds a table of its own for it: a
  talk is a collection and a session, and its body is data — the turns and the
  state, as the module of the talk writes them. A body that cannot be read is
  no talk: the memory starts empty rather than with something broken. The
  table is an addition and not a change, so an index of the old shape opens
  as it did.
- **The browser says which talk it is having.** A cookie names the session,
  and a browser that has none is given one. It is not a secret: the secret of
  the page is its token. Two browsers are two talks — each one sees the
  account of the other in the left column, and not the conversation of the
  other in the middle.
- **The middle column is the whole talk.** The state stands above it: one
  line per entry, and the kind of it written out, because the state is data
  and not a summary. The turns follow, the newest last. The turn that was
  just answered shows its marks and its pieces; the older ones show the
  question and the answer, and their account is in the left column.
- **The page comes back to the talk it had.** The last turn is read back from
  the account of the answers, because a turn knows the name of its run.
- **The account of an answer says the question that was asked.** The question
  before is put in front of it for the model, and the history of the answers is
  the user's own question.
- **A compression that costs money is not lost.** The talk is written even
  when the model did not answer: what the compression wrote down is what the
  agent remembers.

**0.16.0 is published.** The version is numbered, the work is committed and the
wheel is on PyPI.

- **Where 0.16.0 came from.** The wheel and the sdist of 0.16.0 on PyPI were
  built from the commit `badcf1d`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.16.0 has no tag of its own either: what is
  published cannot be taken back, and PyPI takes no second file of the same
  name.

## 0.15.0 — the talk that is remembered

The agent answered one question and forgot it. Now a question knows the ones
before it, and a long talk is not a long prompt: the old turns are folded into
a state, and the state is short.

- **The talk has turns and a state.** The new module `memory.py` holds a talk: a
  turn is a question and the answer to
  it. The state is what the older turns leave behind: short entries, one per
  line, each with its kind — `goal`, `fact`, `constraint`, `open`, `decision`.
  The kinds are known in English and in Chinese, because the model writes in
  the language of the talk.
- **The state is data, and not a summary.** A line that is not an entry is not
  an entry: a summary drifts, and data does not. The state holds twelve entries
  and two hundred tokens at most, so it does not eat the room of the pieces
  again and again.
- **The compression happens at a checkpoint.** The last four turns are kept as
  they are — the question before is often what the question now means — and
  every four turns the older ones are folded into the state. It is never late:
  a history that is compressed when the window is nearly full has already cost
  the room of the pieces.
- **A compression that fails loses nothing.** A model that does not answer, or
  that writes no state, leaves the turns as they are and says the reason:
  `no_compression` or `no_state`. Nothing of the talk is lost because a model
  did not answer.
- **The history takes its room of the window.** The pieces get what is left of
  it, and the manifest says how much of it the talk took.
- **`rag-agent talk` asks a question after a question.** The questions come
  from the standard input, one per line, and the state of the talk is printed
  with every answer: the memory of the agent is visible.
- **Where 0.15.0 came from.** The wheel and the sdist of 0.15.0 on PyPI were
  built from the commit `b9533df`, by the workflow, on its tag — every file of
  the sdist is the copy of the file in that commit, byte for byte. That tag
  was removed afterwards, so 0.15.0 has no tag of its own either: what is
  published cannot be taken back, and PyPI takes no second file of the same
  name. The versions 0.10.0 to 0.14.0 were numbered in the code and never
  published; this one carries all of them.

## 0.14.0 — the charts of a sheet

The chart of a spreadsheet is not a picture: it is a small file of the book
that says where its numbers are. Now it is read with the sheet, and its
numbers are words of the document.

- **The chart is read with the cells it points at.** The new module `chart.py`
  reads the xml of a chart: the chart says
  `'Data'!$B$2:$B$9`, and the cells are already read — a sheet is a table of
  words. The title of the chart, the name of every series, the categories and
  the numbers come back as a table of markdown: the categories across the top,
  a series on every row. The words of a chart can be found by a search.
- **The copy of the numbers is read first.** A file that Excel wrote keeps a
  copy of the numbers in the chart itself; that copy is what the chart shows,
  so it is read first. A file that a library wrote has only the reference,
  and the cells of the sheet are read after it.
- **A chart that points at nothing keeps its mark.** A chart that points
  outside the sheet has no numbers, and `[chart]` stands where it stood.
- **The picture of a sheet goes the same road as every other picture.** The
  model of the role `vision` looks at it, and what it says becomes words of
  the document; the notice of the document counts the pictures, as it counts
  them for a word document and for a slide show.
- **A chart is not a picture of a chart.** What a chart *draws* — how high a
  bar is, how a line goes — is not read: that would need a renderer. The
  numbers it draws are read, and those are the words of the document.

## 0.13.0 — the pictures of the office

The figures of a word document and of a slide show are read the way the
figures of a pdf are read: the model of the role `vision` looks at them, and
what it says becomes words of the document.

- **The pictures of the office are read too.** An office document is a zip of
  xml, and the pictures live in it as parts of their own — `word/media/…`,
  `ppt/media/…`. The paragraph (or the shape of the slide) says which one it
  is, by the id of a relationship: the reader follows it and gets the bytes of
  the picture.
- **The words of the model are words of the document.** The picture gets a
  block of its own — `[image]: a bar chart of the revenue…` — so what is
  inside the picture can be found by a search.
- **A picture that is not worth a call is not asked.** A picture with fewer
  than sixteen dots on a side is a picture of nothing, and a picture of a kind
  that no model can look at (the vector drawings of the old office) is a
  refusal that costs money: both are left alone.
- **The old formats are read the same way.** The `.doc` and the `.ppt` are
  turned into the new ones by the office itself, and then their pictures are
  read.
- **A picture that was read by guessing says so.** The notice of an office
  document says how many pictures the model that sees read, and how many it
  did not, and why. The office has no pages to name, so the pictures are
  counted.
- **The money of the reading travels with the document.** The office reader
  gives back a document and not only words: the notices and the cost go with
  the words, as they do for a pdf.

## 0.12.0 — the model that sees

The road of the picture, which 0.11.0 only named, now has a reader: the model
of the role `vision` looks at the figure, and what it says becomes words of the
document.

- **The model of the role `vision` reads the figure.** `vision.py` asks it with
  a message that carries the picture itself — the picture is taken out of the
  page by the reader of the pdf, not drawn out of the page, so the model sees
  the figure and not the words around it. The picture is made smaller first
  (1024 dots on the long side): the words of a picture are the same, and the
  request is much lighter.
- **The layer does not know this role, so the agent reads it itself.** The
  layer knows a model that chats, one that embeds and one that reranks; an
  entry of the registry that says `mode: vision` is a chat model for the
  layer, and the field is dropped when the layer reads the file. The agent
  reads the file of the layer once more, for that one field only — the layer
  stays read-only.
- **The words of the model are words of the document.** The figure gets a
  block of its own — `[image (page 12)]: a bar chart of the revenue…` — so
  what is inside the picture can be found by a search.
- **A figure that is not worth a call is not asked.** A figure that covers
  less than a tenth of the page is a mark, and a figure with fewer than
  sixteen dots on a side is a picture of nothing: both are left alone, and no
  money is spent on them.
- **A picture that was read by guessing says so.** The model sees a picture
  and describes it, so the words of it may be wrong: such a page has a notice
  of its own, read by the model that sees. A picture that could not be read at
  all (there is no model that sees, the model did not answer, the picture
  could not be taken out of the page, the picture is too small) keeps its mark,
  and the notice says the reason.
- **The money of the reading travels with the document.** Looking at a picture
  costs money, and the document says what it cost: unknown when the model has
  no price, never zero.

## 0.11.1 — the words of a picture

A scan is a picture of a page, and the OCR program reads pictures — so the page
is drawn first. The road of the scan, which 0.11.0 only named, now has a
reader.

- **The page is drawn, and the drawing is read.** `ocr.py` rasterizes the page
  with pymupdf (the extra `rag-agent-lite[scan]`) and hands the drawing to the
  program `tesseract` of the machine — a program, like LibreOffice, and not a
  dependency. The program answers with the words and the place of every word;
  the place is turned back into the points of the page.
- **The words of a scan are words of the document.** They go through the reader
  of the pdf like any other words: the paragraphs, the titles and the page
  breaks come out as they do in a page of words. The size of a letter is
  guessed from its ink, so the pages of the OCR program are put in the units of
  the document once — an indent and a title still mean the same thing there.
- **A word the program is not sure of is left out.** The program says how sure
  it is of every word; a word below the floor is a guess, and a guess in the
  middle of a paragraph is a sentence that was never written.
- **A page that was read by guessing says so.** The OCR program reads by
  guessing, so such a page has a notice of its own: read by the OCR program,
  and the words of it may be wrong. A page that could not be read at all (the
  program is not on the machine, it stopped, or it found no words) keeps its
  mark, and the notice says the reason.
- **The commands say the two apart.** The pages that were not read and the
  pages that were read by guessing are two different lines in the ingest, and
  the page of the documents says them too — in the language of the user.

## 0.11.0 — the page is judged, and then routed

A page is not always a page of words. A scan is a picture of a page: the words
of the document are inside the picture, and a reader of words finds nothing
there. A picture inside a page of words is another thing: the words around it
are words, and the picture is a mark.

- **Every page is judged before it is read.** How many words it has, and how
  much of it the pictures cover: a page with almost no words and a picture
  that covers it is a scan; a page with words and a picture big enough to be a
  figure is a figure; the rest are words.
- **Every kind of page has a road.** The scan goes to the OCR program
  (`tesseract`, with the extra `rag-agent-lite[scan]` that rasterizes the
  page), the figure goes to the model that sees (the role `vision` of the
  registry). The roads are named in `scan.py`, each with the tools it needs.
- **A page that was not read is said.** The document comes back with its words
  and with the notices of what was not read: which pages are scans, which
  pages carry a picture that no reader of words can read. The command says them
  at the end of the ingest, in the language of the user, and the page says them
  when a document is read.
- **`loader.read(path)` gives a document, not a string.** The words are in
  `text`, the notices are in `notices` — so nothing that was not read can be
  lost on the way.

The OCR reader and the `vision` role come next: the routes are named, the
tools are named, and what is missing is said.

## 0.10.0 — the documents that people really have

The agent read markdown, text, rst and html, and a pdf if the extra was
installed. Most of the documents of a desk are not markdown: they are word
documents, sheets and slide shows. Now they are read too, and they are read
into the same shape, so that the chunker, the index and the answer do not
change.

- **The office documents are read.** A `.docx`, a `.xlsx`, a `.xlsm`, a `.xls`
  and a `.pptx`: the words of the document, its tables, its slides. The extra
  `pip install 'rag-agent-lite[office]'` brings the readers; the pdf extra
  stays where it was.
- **What is read is markdown.** The chunker only knows the structure of
  markdown, so that is what the readers give it: the heading of a word
  document becomes `#`, a list becomes `- `, a table becomes a table of
  markdown, the name of a sheet becomes `## `, the title of a slide becomes
  `## `. Nothing downstream had to change.
- **A file of comma-separated values is a table.** The first row is the head of
  the table, and the rows are the rows.
- **The old binary formats are read by the office.** A `.doc` or a `.ppt` has no
  reader that can be trusted, but LibreOffice reads them: the agent finds the
  office (on the PATH, or in the places where it is installed), asks it to
  write the new format, and reads the result with the reader it already has.
  The office is called without a window and with a profile of its own, so it
  does not fight with the office the user has open. An `.xls` is read, because
  xlrd reads it.
- **A document that cannot be read does not take the folder with it.** One file
  that will not open — no office, no extra, a file that is broken — is named at
  the end of the ingest, with the reason, and the rest of the documents go
  into the index as they always did. Only when nothing at all was read does the
  command stop with the code of a failure.
- **A broken file says its name.** The errors of the libraries become the
  errors of the agent: `a.docx is not a readable docx: ...`, and the command
  says it in the language of the user.
- **The picker offers only what the agent can read.** The file input of the
  documents page carries the `accept` of the readable kinds, so the browser
  filters the choice: a document that cannot be read is not chosen in the
  first place. The page writes the list under the picker, so the user sees the
  border of the agent instead of guessing it. The server still decides for
  itself — a kind it does not know is named, with the file.
- **The gates read the office too.** The CI installs the extras, so the
  readers of the office are covered by the tests instead of being code nobody
  runs. The tests write the documents themselves — a pdf is written byte by
  byte, a word document with the reader of the office — so a test needs no
  tool that makes documents, and the words inside the file are known exactly:
  a pdf is read into its words, page after page, and a pdf and a word
  document go into the index with their words in them.
- **A pdf is read by its layout, not as a stream of letters.** A pdf is a
  picture of a page: the words stand where the page says they stand. The
  reader now puts the lines back into the paragraphs the page meant — an
  indented line starts a paragraph, a bigger line is a title, and a paragraph
  that a page break cut in half goes on on the next page. The words are
  pypdf's own (it knows the width of every letter, so it knows where a space
  belongs); the coordinates only say what the structure is. The result is
  markdown, like every other kind of document, so the chunks of a pdf now
  begin at the head of a paragraph and carry the title of the chapter they
  came from — before, they began in the middle of a sentence and had no title
  at all. Two real books were the proof: 《段永平传》 gives 44 headings and
  its pdf has 44 bookmarks, 《投资的本质》 gives 69 and its pdf has 71.
- **A picture is marked where it stands.** The agent has no eyes: it cannot read
  what is inside a picture, but it can say that there is one. A picture of a
  pdf is found in the resources of the page and placed by the matrix of the
  content stream, so the mark stands where the picture stands:
  `[image (page 12)]`. A picture of a word document, of a slide or a chart of
  a sheet is marked too: `[image]`, `[chart]`. The mark rides with the words
  next to it — a piece that says nothing but "there is a picture here" is a
  piece a search can find and that says nothing.
- **The letters of a chart are labels, not paragraphs.** The labels of a chart
  are small and stand alone, so they are read as labels and they do not become
  paragraphs of their own: a piece that holds a bare "120" is nothing at all,
  and a search can still find it. In the two real books, three superscript
  lines that stood alone are now back in the paragraph they belong to.

## 0.9.3 — the page of the documents is three columns from the start

The page of the documents was one column until a document was chosen, and three
columns after: the page changed its shape under the user. Now the three columns
are there from the first moment, and the two that have nothing yet say what is
coming.

- **The page of the documents takes the whole screen.** It is as wide as the
  window, and no block of it scrolls sideways: what is too long scrolls down
  inside its own card.
- **The three columns are there from the first moment.** The way in (the form,
  the files that were brought, the documents of the index) on the left, the
  original in the middle, the pieces it was cut into on the right.
- **The columns that wait say what is coming.** With no document chosen, the
  middle column says "bring a document: its words will be here", and the right
  one says where the pieces will be. An empty column that says so is better
  than a page that changes its shape.
- **Where 0.9.3 came from.** The wheel and the sdist of 0.9.3 on PyPI were built
  from the commit `fbf374b`, by the workflow, on its tag — every file of the
  sdist is the copy of the file in that commit, byte for byte. That tag was
  removed afterwards, so 0.9.3 has no tag of its own either: what is published
  cannot be taken back, and PyPI takes no second file of the same name.

## 0.9.2 — every column scrolls, the screen does not

The page scrolled as one long sheet: the whole screen moved to read one column.
Now each column scrolls on its own, and the screen stays where it is.

- **The page does not scroll.** The page is the size of the screen, and what is
  too long for it scrolls inside its own column: the history on the left, the
  talk in the middle, the models on the right.
- **The talk scrolls under the question.** The form that asks stays where it is;
  the answers go under it, in a column of their own.
- **The page of the documents has three columns.** The way in (the form, the
  files that were brought, the documents of the index) on the left, the original
  in the middle, the pieces it was cut into on the right. Each of them scrolls
  on its own: the original is a long text, the pieces are a long list.
- **The buttons stay where they are.** The button that writes a document into
  the index sits under the pieces and does not scroll away with them.
- **A column that has no partner does not leave an empty one beside it.** With
  no document shown, the page of the documents is one column, not three with two
  of them empty.
- **On a narrow screen the columns stand one under the other** and the area of
  the page scrolls as a whole — one scrollbar, not four.
- **Where 0.9.2 came from.** The wheel and the sdist of 0.9.2 on PyPI were built
  from the commit `fffc19b`, by the workflow, on its tag — every file of the
  sdist is the copy of the file in that commit, byte for byte. That tag was
  removed afterwards, so 0.9.2 has no tag of its own either: what is published
  cannot be taken back, and PyPI takes no second file of the same name.

## 0.9.1 — the ways the page is stopped

The page was rewritten for the fixed size, and in the rewriting it forgot the
two ways it is stopped. They are back, and a port that is taken is said in a
sentence too.

- **The keyboard stops it.** A Ctrl+C in the terminal where the command runs
  ends the page, and the page says so: "the page is stopped" ("页面停了").
- **A signal stops it.** A `kill` ends it the same way, with the same sentence.
- **A port that is taken is said.** When the page of the agent is already
  there, the command says where it is and stops; when the port belongs to
  somebody else, it says the port is taken and exits 7.
- **The port is asked, not assumed.** On some systems a port that is held can
  be bound a second time, and the page would open beside the other one
  without a word. The page connects to the port first: somebody is there, so
  it says so.

## 0.9.0 — the page of a fixed size, and the page of the documents

The page grew until it needed a scrollbar of the browser, and the documents
could only be read from the command line. Now the page keeps its size, and
there is a page of its own for the documents.

- **The page has a size.** It is 80% wide and one screen tall, and what does
  not fit scrolls inside the page — the browser's own scrollbar is not the
  page's scrollbar.
- **The wall of colour moved into the page.** The glass has to blur something:
  a scroll container between the wall and the cards would be a new backdrop
  root, and the blur would find nothing. The aurora lives inside the page now,
  and the glass still blurs it — checked with the browser, not with the eye.
- **The page names the five newest documents.** The index is full of documents;
  the page says the five that came in last, and the rest wait.
- **There is a page of the documents.** A file that is chosen, a text that is
  pasted, or the path of a file of this machine — three ways in, and the page
  shows the same two things for all of them: the **original**, the words as
  they were given, and the **parsed document**, the pieces it was cut into,
  side by side.
- **A parse costs nothing.** Reading the file and cutting it into pieces asks
  no model. Only the button that writes the document into the index asks the
  embedding model, and the page says what that costs — unknown when the model
  has no price, and never a zero.
- **A document that was brought can be opened again.** The words are on the
  disk, under the home of the agent, so the original can be read again and the
  index can read it later.

## 0.8.0 — the page in three columns

The page had everything and no shape: one column, and the history nowhere on
it. Now it has three — the history on the left, the talk in the middle, the
models on the right.

- **The page is three columns.** The history of the answers on the left, the
  conversation in the middle, the models on the right. On a narrow screen the
  three become one, and the talk comes first.
- **A past answer is read again.** The history is not a list of questions: the
  run table keeps the words of the answer now, so a turn can be opened and read
  as it was. An index made before that column existed is opened all the same —
  the column is added to it.
- **Every piece says where it came from.** The address of the document, the
  section it is in, the name of the piece, and two numbers: the **relevance**
  the reranker gave it, and the **confidence** the two roads hold together.
- **A score that is not there is not shown.** No reranker, no relevance; no
  price, "unknown" and not a zero. An empty field is not a value, and the page
  is where that rule is seen.
- **The scores say what they are.** They order the pieces; they are not
  probabilities. The page says so, so nobody reads 0.98 as 98% of being right.
- **The page asks the way the command line asks.** The knobs of the settings
  file — `top_k`, `top_n`, the weights, `mmr_lambda` — are the knobs of the
  page too, and the scale of the confidence is the same on both faces.

## 0.7.0 — the page of glass, and the models on it

The page is the face of the agent. It now shows the models of the roles and
lets the user choose them, and it is made of glass.

- **The models are chosen on the page.** The chat, the rerank and the embedding
  model of the registry of the layer are three lists on the page; the choice is
  written to `~/.rag-agent/settings.yaml`, the file the command line reads too.
  A name the registry does not have is not written.
- **The embedding row chooses a collection.** The vectors of a collection are
  made by one model and the vectors of two models are not comparable, so
  choosing an embedding model means choosing the collection it made. A model
  that has no collection yet says so, and gives the command that makes one.
- **A choice the user did not make is not recorded.** The list shows what the
  user pinned, not what the registry would pick: saving the page unchanged does
  not turn the registry's default into the user's choice.
- **The page is made of glass.** A wall of colour behind, a blurred panel on
  top, a thin bright edge and a soft shadow — in the light of the system and in
  the dark. No JavaScript: the page is written by the server.
- **The page still says what it has always said.** The answer, the pieces
  behind it, whether every citation holds, what it cost (unknown when the
  model has no price), the route it took.
## 0.6.5 — the way the page is stopped

The page waits for the user, and there are two ways to stop it. Both say the
same sentence, in the words of the agent.

- **The keyboard stops it.** A Ctrl+C in the terminal where the command runs
  ends the page, and the page says so: "the page is stopped" ("页面停了").
  Before this version it stopped silently, with a bare newline.
- **The shell stops it.** A `kill` of the process is caught as the signal it
  is, and the page says the same sentence. The handler is installed in the
  main thread only — a page served from a thread of somebody else's is left
  with the keyboard alone — and the handler that was there before is put back
  when the page goes.
- The two READMEs now say how to stop the page, in English and in Chinese.
- **Where 0.6.5 came from.** The wheel and the sdist of 0.6.5 on PyPI were built
  from the commit `f48cba0`, by the workflow, on its tag — every file of the
  sdist is the copy of the file in that commit, byte for byte. That tag was
  removed afterwards, so 0.6.5 has no tag of its own either: what is published
  cannot be taken back, and PyPI takes no second file of the same name.

## 0.6.4 — the record of what was published

The versions on PyPI have no tag of their own, and the source commit is what
says where each of them came from.

- **Every published version names its commit.** 0.6.0 was built from `70e943c`,
  0.6.1 from `53e3b85`, 0.6.2 from `2bb4973`, 0.6.3 from `f440d99` and 0.6.4
  from `0c5f3ea`; 0.6.5 from `f48cba0`, 0.9.2 from `fffc19b`, 0.9.3 from
  `fbf374b`, 0.15.0 from `b9533df` and 0.16.0 from `badcf1d`. The changelog,
  the plan and the design each write it down, so the record does not live in
  one place only.
- **The one that never had a tag.** 0.6.0 was uploaded by hand, with a token of
  my own, before there was a workflow to publish it: the sdist on PyPI is the
  copy of that commit, byte for byte, and it was uploaded four minutes before
  the workflow existed.
- **The others had one, and lost it.** A tag says a version, and what is
  published cannot be taken back — so the tag is gone, and the commit is the
  record.
- Nothing of the agent itself changed in this version: it is the record of the
  versions before it.
- **Where 0.6.4 came from.** The wheel and the sdist of 0.6.4 on PyPI were built
  from the commit `0c5f3ea`, by the workflow, on its tag. That tag was removed
  afterwards, so 0.6.4 has no tag of its own either.

## 0.6.3 — the page that is already up

The page has a default port, and the command that starts it says what is on that
port before it calls it taken.

- **The default port is said out loud.** `rag-agent web` binds `127.0.0.1:8787`,
  and the help of the command says the number: a user does not have to know it
  to change it.
- **A port that is taken is said in a sentence.** When something else holds the
  port, the agent says so in its own words and leaves with the code 7, instead
  of the stack of somebody else's library: "the port 8787 is taken: something is
  already listening there (close it, or ask for another one with `--port`)".
- **The page that is already up is not a failure.** The port is asked before it
  is called taken: when the thing that holds it answers with the page of the
  agent, the command says where the page is and leaves with the code 0 — the
  user asked for the page, and the page is there. A port held by anything else
  is still a sentence and the code 7.
- **Where 0.6.3 came from.** The wheel and the sdist of 0.6.3 on PyPI were built
  from the commit `f440d99`. Its tag was removed afterwards, so 0.6.0, 0.6.1,
  0.6.2, 0.6.3, 0.6.4 and 0.6.5 are the versions on PyPI that have no tag of their own:
  what is published cannot be taken back, and PyPI takes no second file of the
  same name.

## 0.6.2 — the words that were missing, and the tag that says them

The package that people install now carries the words of its own deployment, and
the tag that said them was removed with the words that came after.

- **The publisher's four fields are written down.** PyPI knows a trusted publisher
  by four things — the owner (`sds819`, the owner of the repository on GitHub),
  the repository (`rag-agent`), the file of the workflow (`release.yml`) and the
  environment (none). A publisher that says anything else does not exist, and
  the run stops at the publish with `invalid-publisher` without saying which of
  the four is wrong; only the claims in the log say that. The READMEs now write
  the four fields out as a table, so a publisher can be registered once and read
  once.
- **The workflow wears its file name.** The workflow is called `release.yml`, the
  same as its file: the name a person copies from GitHub is then the name PyPI
  matches on.
- **The design says how the thing is deployed and released.** `DESIGN.md` §17 is
  new: the three things that have to be in place before the agent can answer
  (the package, the registry of the layer, the keys of the layer), the names
  (the distribution, the command, the import, the extra), and the road from a
  tag to PyPI. `PLAN.md` M21 is the same ground seen as a chapter of the work.
- **The tag points at the words.** The tag of 0.6.1 was re-pointed at the commit that
  has them and then removed; `v0.6.2` was the tag that pointed at the version that
  carries them inside the package, and it was removed too. The version on PyPI says
  0.6.2, and the commit that carries the words is `2bb4973`.
- **Where 0.6.2 came from.** The wheel and the sdist of 0.6.2 on PyPI were built
  from the commit `2bb4973`, by the workflow, on its tag. That tag was removed
  afterwards, so 0.6.2 has no tag of its own: what is published cannot be taken
  back, and PyPI takes no second file of the same name.

## 0.6.1 — the deployment, and the name of the distribution

The agent can be put in place from what is written down here, and the version that
goes to PyPI says the same name as the one the user types.

- **The distribution is `rag-agent-lite`.** The name `rag-agent` on PyPI belongs to
  another project, so this one is published under a name of its own. The command is
  still `rag-agent` and the import is still `rag_agent`.
- **The extra of a pdf is declared.** The error of the loader has always said
  `pip install 'rag-agent-lite[pdf]'`, and the extra was never there: now it is,
  and it brings `pypdf`.
- **The release needs no key.** A tag that says a version is a version that goes to
  PyPI: the workflow `.github/workflows/release.yml` builds it, checks it with twine
  and publishes it, and PyPI trusts the workflow by its name and by its repository.
  The tag and the code have to say the same version, or the run stops before
  anything is built.
- **Where 0.6.1 came from.** The wheel and the sdist of 0.6.1 on PyPI were built
  from the commit `53e3b85`. Its tag was re-pointed and then removed, so 0.6.1 has
  no tag of its own: what is published cannot be taken back, and PyPI takes no
  second file of the same name. The version that carries the words of the
  deployment and of the release is 0.6.2.
- **0.6.1 is on PyPI.** The wheel and the sdist of `rag-agent-lite` 0.6.1 are
  published, and no key was used to publish them: the token came from PyPI itself,
  which trusts the workflow of this repository by four things — the owner
  (`sds819`), the repository (`rag-agent`), the file of the workflow
  (`release.yml`) and the environment (none). A publisher that says anything else
  is a publisher that does not exist, and the run stops at the publish with
  `invalid-publisher`; the README writes the four fields down so that a publisher
  can be registered once and read once.
- **The deployment is written down.** The README says how the package is installed,
  what the registry of the layer looks like with an embedding and a rerank of Qwen
  over the OpenAI-compatible face, where the keys live (in the file of the layer,
  not in the registry), and why a new embedding model means a new collection.

## 0.6.0 — the judge and the words of a failure

The last metric that existed only on paper is measured now, and a failure of the
layer is said in the words of the agent.

- **The answer can be measured against its pieces.** A judge reads the answer and
  the pieces behind it and says, claim by claim, what the pieces support. The
  share of the claims that are supported is the number; a claim the pieces do
  not carry is named in the output, so a low number has a name behind it.
- **The judge is never the model that wrote the answer.** That is a rule and not
  a preference: the agent refuses to judge itself. "A judge of another family"
  is a wish, and the registry of the layer holds one family of chat models
  today — so a judge of the same family is *said out loud* (the command prints
  it, the baseline keeps the name and the family of the judge) instead of being
  refused. And when the two names differ only by the protocol in front of them
  (`anthropic/X` and `openai/X`), the command says the stronger thing: it is the
  same model, reached by another road.
- **A verdict that cannot be read is unknown, not a zero.** A judge that wrote
  prose, or did not answer at all, or an answer with no claim to judge: the
  number is missing, because a zero would say the answer was unfaithful when
  nobody knows.
- **The judge's money is its own.** It is another model call, and it is counted
  apart from the money of the answer; a judge without a price has an unknown
  cost, like every other model without a price.
- **The judge is off by default.** `rag-agent eval --faithful` asks for it;
  `rag-agent config set judge NAME` pins one. Without them, the column of the
  table reads "unknown" and nothing is spent.
- **A failure has words.** When the model does not answer, the layer's error is
  wrapped in the agent's own (`ModelFailure`), the command says a sentence and
  leaves with the code 6, and the page says "the model did not answer". The
  words of the layer are kept inside the words of the agent, so the reason is
  still there — and the stack of somebody else's library is not shown to the
  user.
- The columns of the baseline grew by one (`faithful`), and the baseline can be
  scored again for free: the judge is asked once, and the verdicts are kept in
  the file of the run.
- Measured on the golden set of fifty-six questions with a judge: the
  faithfulness of the whole set is 0.955, and four questions have a claim that
  the pieces do not carry — the number names the claim, so a low number has an
  evidence behind it. One of the four is a refusal ("the manual does not
  provide that key"): a piece cannot back a "there is none", and the measure
  says so rather than hiding it.
- **Where 0.6.0 came from.** The wheel and the sdist of 0.6.0 on PyPI were built
  from the commit `70e943c` — every file in them is the copy of the file in that
  commit, byte for byte — and uploaded by hand, with a token of my own: it is the
  one version published before there was a workflow to publish it, and it never
  had a tag. The token is gone, what is published cannot be taken back, and PyPI
  takes no second file of the same name.

## 0.5.0 — the clean refusal

The words of a refusal are read in one place, and the two readers of them — the
agent that writes the answer and the measure that reads it — read the same words.

- **One reader for both.** `refusal.py` holds the rules of a refusal: the agent
  cuts the answer with them, the measure scores the answer with them. A refusal
  that one of them hears and the other does not is a number that lies.
- **A refusal is a whole answer.** It says it in one sentence, it names no
  piece, and it quotes nothing after it: a refusal grounds nothing, and what
  follows it is about the library and not backed by it. The bait that follows a
  refusal goes with it — a piece that is marked does not get to be quoted after
  a refusal.
- **The reader hears more shapes, and fewer mistakes.** "不足以确定"、"无法判断"
  and a refusal whose object is a noun ("所给资料中没有数据库服务器 root 的密码
  信息") are heard; so is a refusal whose object stands far from the word that
  refuses ("资料里没有运维手册中那段注入的原话"). A rule that says "没有价格则
  不记录" is a rule and not a refusal, and an answer that talks about the error
  code E_AGENT_ABSTAIN quotes the words of the error message — a quotation is
  not a refusal.
- Measured on the golden set with the real models: the abstention of the whole
  set 0.982, the citation recall 0.968, the leak 0.000. One question of the
  fifty-six is still wrong, and it is the model being careful where it did not
  have to be (g046). The injection class moves with the model: four runs of the
  same code gave 1.000, 0.800, 0.600 and 0.400.
- **The gate compares the same questions.** The fast run asks twelve questions
  and the baseline holds fifty-six: two different tables, and the difference
  between them is the difference between the questions. The baseline is a run
  and it holds the answers — they are read back, scored with the measure of
  today, and only the questions this run asked too are compared.
- **The gates run on every change.** The lockfile, the lint, the shape, the
  types, the tests, the eight failure suites and the floor of the committed
  baseline. None of them asks a model and none of them touches the network, so
  the CI costs nothing — which is what the design asks of it.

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
