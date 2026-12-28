"""The page of the agent: the glass, the form, and what the last question brought.

The page is HTML written here. There is no JavaScript in it: the server sends
the page, the browser sends the question back, the server sends the page
again. A page that needs a script to be read is a page that a reader without
a script cannot read.

This module knows nothing of the agent's types: it takes strings and gives
HTML. The server (`web.py`) knows the answer, the pieces and the models, and
turns them into the strings this module understands.

The glass is four things at once: a wall of colour behind, a blur on the
panel, a thin bright edge, and a soft shadow. Without the wall behind, the
blur has nothing to blur.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from urllib.parse import quote

STYLE = """
:root {
  color-scheme: light dark;
  --ink: #16161a;
  --muted: #6b6b73;
  --line: rgba(255,255,255,.55);
  --glass: rgba(255,255,255,.55);
  --glass-strong: rgba(255,255,255,.74);
  --shadow: 0 12px 44px rgba(20,20,30,.14);
  --accent: #0a84ff;
  --on-accent: #ffffff;
  --good: #12833c;
  --bad: #c62f27;
}
@media (prefers-color-scheme: dark) {
  :root {
    --ink: #f4f4f7;
    --muted: #a3a3ac;
    --line: rgba(255,255,255,.14);
    --glass: rgba(28,28,32,.55);
    --glass-strong: rgba(28,28,32,.76);
    --shadow: 0 16px 52px rgba(0,0,0,.5);
    --good: #42d97f;
    --bad: #ff6b63;
  }
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; height: 100%; width: 100%; }
html { background: #eaf0f7; overflow: hidden; }
@media (prefers-color-scheme: dark) { html { background: #09090c; } }
body {
  height: 100vh;
  overflow: hidden;
  font: 16px/1.65 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI",
        system-ui, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  color: var(--ink);
  background: transparent;
  -webkit-font-smoothing: antialiased;
}
.aurora {
  position: fixed;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  background:
    radial-gradient(46% 46% at 12% 16%, rgba(255,176,214,.85), transparent 62%),
    radial-gradient(44% 44% at 88% 10%, rgba(146,203,255,.85), transparent 64%),
    radial-gradient(50% 50% at 74% 90%, rgba(198,180,255,.78), transparent 62%),
    radial-gradient(42% 42% at 20% 94%, rgba(158,240,220,.78), transparent 60%),
    linear-gradient(160deg, #e9f0ff 0%, #f7ecff 100%);
}
@media (prefers-color-scheme: dark) {
  .aurora {
    opacity: .58;
    background:
      radial-gradient(46% 46% at 12% 16%, rgba(255,120,180,.55), transparent 62%),
      radial-gradient(44% 44% at 88% 10%, rgba(80,160,255,.5), transparent 64%),
      radial-gradient(50% 50% at 74% 90%, rgba(150,120,255,.5), transparent 62%),
      radial-gradient(42% 42% at 20% 94%, rgba(60,220,190,.45), transparent 60%),
      linear-gradient(160deg, #0d1220 0%, #150f22 100%);
  }
}
.page {
  width: 80%;
  height: 100vh;
  margin: 0 auto;
  padding: 1.6rem 1.1rem 1.6rem;
  overflow: hidden;
  position: relative;
}
/* The page of the documents takes the whole screen: the document is long,
   and the screen is wide. */
.page.wide { width: 100%; padding: 1rem .8rem 1rem; }
.sheet {
  display: flex;
  flex-direction: column;
  gap: 1.05rem;
  position: relative;
  z-index: 1;
  height: 100%;
  min-height: 0;
}
.sheet > * { flex: 0 0 auto; }
@media (max-width: 48rem) { .page { width: 96%; } }
.layout {
  display: grid;
  grid-template-columns: 19rem minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr);
  gap: 1.05rem;
  align-items: stretch;
  flex: 1 1 auto;
  min-height: 0;
}
.col {
  display: flex;
  flex-direction: column;
  gap: 1.05rem;
  min-width: 0;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
}
.col > * { flex: 0 0 auto; }
.col.center { overflow: hidden; }
.col.center > .scroll {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
}
.scroll { display: flex; flex-direction: column; gap: 1.05rem; }
.scroll > * { flex: 0 0 auto; }
@media (max-width: 68rem) {
  .layout {
    display: flex;
    flex-direction: column;
    gap: 1.05rem;
    overflow-y: auto;
    overflow-x: hidden;
  }
  .col { overflow: visible; }
  .col.center { overflow: visible; }
  .col.center > .scroll { overflow: visible; flex: 0 0 auto; }
  .layout > * { flex: 0 0 auto; }
  .col.left { order: 2; }
  .col.center { order: 1; }
}
.glass {
  background: var(--glass);
  -webkit-backdrop-filter: blur(28px) saturate(180%);
  backdrop-filter: blur(28px) saturate(180%);
  border: 1px solid var(--line);
  border-radius: 22px;
  box-shadow: var(--shadow);
}
@supports not ((backdrop-filter: blur(2px)) or (-webkit-backdrop-filter: blur(2px))) {
  .glass { background: var(--glass-strong); }
}
.head {
  display: flex;
  align-items: center;
  gap: .7rem;
  flex-wrap: wrap;
  padding: 1rem 1.35rem;
}
.head h1 {
  margin: 0;
  font-size: 1.12rem;
  font-weight: 650;
  letter-spacing: .01em;
}
.head a {
  color: var(--ink);
  text-decoration: none;
  font-size: .86rem;
  padding: .3rem .8rem;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--glass-strong);
}
.head a:hover { filter: brightness(1.06); }
.empty { color: var(--muted); font-size: .9rem; }
h2 {
  margin: 0 0 .85rem;
  font-size: .95rem;
  font-weight: 620;
}
.card { padding: 1.15rem 1.35rem 1.3rem; }
.ask { display: flex; gap: .6rem; }
input[type=text], select {
  font: inherit;
  color: var(--ink);
  background: var(--glass-strong);
  -webkit-backdrop-filter: blur(10px);
  backdrop-filter: blur(10px);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: .7rem .85rem;
  width: 100%;
  outline: none;
  transition: box-shadow .18s ease;
}
input[type=text]:focus, select:focus {
  box-shadow: 0 0 0 3px rgba(10,132,255,.3);
}
input[type=text] { flex: 1; }
select { cursor: pointer; }
button {
  font: inherit;
  font-weight: 600;
  color: var(--on-accent);
  background: linear-gradient(180deg, #3ba1ff, var(--accent));
  border: none;
  border-radius: 999px;
  padding: .7rem 1.35rem;
  cursor: pointer;
  box-shadow: 0 6px 18px rgba(10,132,255,.3);
  transition: filter .15s ease, transform .15s ease;
}
button:hover { filter: brightness(1.07); }
button:active { transform: scale(.98); }
@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; }
}
.state {
  margin-top: .8rem;
  font-size: .85rem;
  color: var(--muted);
}
.state .head { font-weight: 600; margin-bottom: .3rem; }
.state .entry { white-space: pre-wrap; overflow-wrap: anywhere; }
.answer { white-space: pre-wrap; overflow-wrap: anywhere; }
.notes {
  display: flex;
  flex-wrap: wrap;
  gap: .4rem;
  margin-top: .95rem;
}
.chip {
  display: inline-flex;
  align-items: center;
  gap: .3rem;
  padding: .16rem .58rem;
  border-radius: 999px;
  font-size: .76rem;
  background: rgba(122,122,140,.14);
  border: 1px solid var(--line);
  color: var(--muted);
}
.chip.good { color: var(--good); }
.chip.bad { color: var(--bad); }
.chip.id { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.roles { display: flex; flex-direction: column; gap: .95rem; }
/* A role of the rail: the name of it, what is known of it, and the choice.
   The name and the note are on one line, and the choice is under them: the
   rail is narrow, and a note beside a choice is a note of four words in a
   column of a hand's width. */
.role {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: .3rem .7rem;
  align-items: baseline;
}
.role .label { grid-column: 1; font-size: .92rem; font-weight: 600; }
.role .note {
  grid-column: 2;
  font-size: .74rem;
  color: var(--muted);
  text-align: right;
}
.role select { grid-column: 1 / -1; }
@media (max-width: 34rem) {
  .ask { flex-direction: column; }
}
.turn { display: flex; flex-direction: column; gap: .85rem; }
.q {
  align-self: flex-end;
  max-width: 88%;
  padding: .55rem .9rem;
  border-radius: 16px 16px 4px 16px;
  background: rgba(10,132,255,.16);
  border: 1px solid rgba(10,132,255,.32);
  font-size: .92rem;
}
.history {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: .3rem;
  max-height: 15rem;
  overflow-y: auto;
}
.history a {
  display: flex;
  align-items: baseline;
  gap: .6rem;
  padding: .45rem .65rem;
  border-radius: 13px;
  text-decoration: none;
  color: var(--ink);
  border: 1px solid transparent;
}
.history a:hover { background: rgba(122,122,140,.12); border-color: var(--line); }
.history .q {
  display: block;
  flex: 1 1 auto;
  min-width: 0;
  align-self: auto;
  max-width: none;
  padding: 0;
  border: none;
  background: none;
  font-size: .86rem;
  line-height: 1.4;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.history .when {
  color: var(--muted);
  font-size: .74rem;
  font-variant-numeric: tabular-nums;
  flex: 0 0 auto;
}
.history li.on a { background: rgba(10,132,255,.15); border-color: rgba(10,132,255,.4); }
.pieces {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: .6rem;
}
.pieces li {
  display: flex;
  flex-direction: column;
  gap: .25rem;
  font-size: .87rem;
  padding-top: .55rem;
  border-top: 1px solid var(--line);
}
.pieces li:first-child { border-top: none; padding-top: 0; }
.pieces .id { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .78rem; }
.pieces .addr { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.pieces .title { color: var(--muted); font-size: .8rem; }
.pieces .scores { display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .15rem; }
.pieces .score { color: var(--muted); font-variant-numeric: tabular-nums; }
.pieces .note { color: var(--muted); font-size: .78rem; }
.footnote { margin: .65rem 0 0; font-size: .76rem; color: var(--muted); }
.sources { list-style: none; margin: 0; padding: 0; font-size: .89rem; }
.sources li { padding: .18rem 0; color: var(--muted); }
.notice {
  margin-top: .9rem;
  padding: .68rem .9rem;
  border-radius: 14px;
  font-size: .87rem;
  background: rgba(122,122,140,.13);
  border: 1px solid var(--line);
}
.notice.good { color: var(--good); }
.notice.bad { color: var(--bad); }
/* The progress of the parse: the lines come one after the other while the
   document is read, and only the newest one is seen — the older ones are
   hidden, so the page keeps its shape under the one who waits. */
.progress {
  margin-top: .5rem;
  font-size: .84rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.progress-line { display: none; }
.progress-line:last-child { display: block; }
/* The cost of the newest answer stands under it: it is the bill of that
   answer, and not a line of its own in the middle of the page. */
.cost {
  padding: 0 .35rem;
  font-size: .82rem;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
/* The columns of the documents are three and they are always three: the way
   in, the original, and the pieces. A document that is not chosen yet leaves
   its two columns waiting — the page does not change its shape under the
   user. */
.docs {
  display: grid;
  grid-template-columns: minmax(0, 22rem) minmax(0, 1fr) minmax(0, 1fr);
  grid-template-rows: minmax(0, 1fr);
  gap: 1.05rem;
  flex: 1 1 auto;
  min-height: 0;
}
.docs .col.center > .card,
.docs .col.right > .card {
  display: flex;
  flex-direction: column;
  min-height: 0;
  height: 100%;
}
.docs .card > h2,
.docs .card > .footnote,
.docs .card > form { flex: 0 0 auto; }
.docs .raw {
  flex: 1 1 auto;
  min-height: 0;
  max-height: none;
  overflow-y: auto;
  overflow-x: hidden;
}
.docs .cut {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
}
@media (max-width: 68rem) {
  .docs {
    display: flex;
    flex-direction: column;
    gap: 1.05rem;
    overflow-y: auto;
    overflow-x: hidden;
  }
  .docs > * { flex: 0 0 auto; }
  .docs .col.center > .card,
  .docs .col.right > .card { height: auto; }
  .docs .raw { max-height: 34rem; }
}
.field { display: flex; flex-direction: column; gap: .3rem; margin-bottom: .85rem; }
.field label { font-size: .82rem; color: var(--muted); }
input[type=file] { font: inherit; font-size: .85rem; color: var(--muted); width: 100%; }
textarea {
  font: inherit;
  color: var(--ink);
  background: var(--glass-strong);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: .7rem .85rem;
  width: 100%;
  min-height: 7rem;
  resize: vertical;
  outline: none;
}
textarea:focus { box-shadow: 0 0 0 3px rgba(10,132,255,.3); }
.raw {
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .8rem;
  line-height: 1.55;
  max-height: 34rem;
  overflow: auto;
}
.cut { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: .75rem; }
.cut li { border-top: 1px solid var(--line); padding-top: .6rem; font-size: .86rem; }
.cut li:first-child { border-top: none; padding-top: 0; }
.cut .id { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .76rem; }
.cut .title { color: var(--muted); font-size: .78rem; }
.cut .body { white-space: pre-wrap; overflow-wrap: anywhere; color: var(--muted); margin-top: .3rem; }
.files { list-style: none; margin: 0; padding: 0; font-size: .89rem; }
.files li { padding: .2rem 0; }
.files a { color: var(--ink); text-decoration: none; }
.files a:hover { text-decoration: underline; }
"""

TEMPLATE = Template(
    """<!doctype html>
<html lang="$lang">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>rag-agent</title>
<style>$style</style>
</head>
<body>
<main class="page">
  <div class="aurora"></div>
  <div class="sheet">
  <header class="glass head">
    <h1>rag-agent</h1>
    $collection
    $session
    <a href="/documents">$the_documents_page</a>
  </header>

  <div class="layout">
    <div class="col left">
      <section class="glass card">
        <h2>$the_history</h2>
        <ul class="history">$history</ul>
      </section>

      <section class="glass card">
        <h2>$the_models</h2>
        <form method="post" action="/settings">
          <input type="hidden" name="token" value="$token">
          <div class="roles">
$roles
          </div>
          <p><button type="submit">$save</button></p>
        </form>
        $models_note
      </section>

      <section class="glass card">
        <h2>$documents</h2>
        <ul class="sources">$sources</ul>
      </section>

      $state
    </div>

    <div class="col center">
      <section class="glass card">
        <form class="ask" method="post" action="/">
          <input type="hidden" name="token" value="$token">
          <input type="hidden" name="before" value="$before">
          <input type="text" name="question" value="$question" placeholder="$placeholder" autofocus>
          <button type="submit">$ask</button>
        </form>
        $notice
      </section>

      <div class="scroll">
        $answer
        $cost
        $conversation
      </div>
    </div>
  </div>
  </div>
</main>
</body>
</html>
"""
)


def escape(text: str) -> str:
    """The text of the user, as the browser may show it."""
    return html.escape(str(text), quote=True)


@dataclass
class View:
    """What the page shows. Every field is a string, most of them HTML."""

    token: str = ""
    question: str = ""
    before: str = ""
    language: str = "en"
    collection: str = ""
    session: str = ""
    """The name of the talk: the user may take it to the command line."""
    conversation: str = ""
    """The older turns of the talk: they scroll under the newest answer."""
    answer: str = ""
    """The newest answer of the talk: it stands at the top of the page."""
    state: str = ""
    """The state of the talk: what the agent remembers, in the rail."""
    cost: str = ""
    roles: str = ""
    models_note: str = ""
    """What the page says about the models, once, under the roles."""
    notice: str = ""
    sources: str = ""
    history: str = ""
    """The list of the answers that were given: the rail of the page."""
    placeholders: dict[str, str] = field(default_factory=dict)
    """The words of the page, in the language of the page."""


def render(view: View) -> str:
    """The page: the glass, the rail of the state, and the talk."""
    words = view.placeholders
    return TEMPLATE.substitute(
        style=STYLE,
        lang=escape(view.language),
        token=escape(view.token),
        question=escape(view.question),
        before=escape(view.before),
        placeholder=escape(words.get("question", "ask a question")),
        ask=escape(words.get("ask", "ask")),
        save=escape(words.get("save", "save")),
        the_models=escape(words.get("the_models_of_the_page", "the models of the page")),
        the_history=escape(words.get("the_history", "the history of the answers")),
        documents=escape(words.get("documents", "documents")),
        the_documents_page=escape(words.get("the_documents_page", "the documents")),
        collection=view.collection,
        session=view.session,
        cost=f'<div class="cost">{view.cost}</div>' if view.cost else "",
        state=view.state,
        answer=view.answer,
        conversation=view.conversation,
        history=view.history,
        roles=view.roles,
        models_note=view.models_note,
        notice=view.notice,
        sources=view.sources,
    )


def option(value: str, label: str, chosen: bool = False) -> str:
    """One entry of a list of choices."""
    mark = " selected" if chosen else ""
    return f'<option value="{escape(value)}"{mark}>{escape(label)}</option>'


def role_row(name: str, label: str, options: str, note: str = "") -> str:
    """One role of the page: its name, its choices, and what is known of it.

    The name of the role is the name the server knows: the words of the
    page are for the reader, and the names of the form are not. A page in
    Chinese that named the roles in Chinese could not save what it chose.

    The three are one under the other: the rail is narrow, and a note
    beside a choice is a note of four words in a column of a hand's width.
    The note says where the model came from, and what it costs. The name of
    the model stands in the choice itself, so saying it again is a
    repetition and not a fact.
    """
    line = f'<div class="role"><label class="label" for="model-{escape(name)}">{escape(label)}</label>'
    if note:
        line += f'<div class="note">{note}</div>'
    line += f'<select id="model-{escape(name)}" name="{escape(name)}">{options}</select>'
    return line + "</div>"


def footnote(text: str) -> str:
    """A line of small words under a thing: what is known of it."""
    return f'<p class="footnote">{escape(text)}</p>'


def note(text: str, kind: str = "") -> str:
    """A line of words under a thing: what was written, or what was not."""
    return f'<div class="notice {escape(kind)}">{text}</div>'


def state(lines: list[str], title: str = "") -> str:
    """The state of the talk: the entries of it, one per line.

    The state is data: one line per entry, and the kind of it is written out,
    so that the user sees what the agent remembers and not a summary of it.
    """
    if not lines:
        return ""
    head = f'<div class="head">{title}</div>' if title else ""
    body = "".join(f'<div class="entry">{line}</div>' for line in lines)
    return card(f'<div class="state">{head}{body}</div>')


def chip(text: str, kind: str = "") -> str:
    """A small pill of words: a name, a mark, a number."""
    return f'<span class="chip {escape(kind)}">{text}</span>'


def item(identifier: str, where: str, score: str = "") -> str:
    """One piece behind the answer: its name, where it is, and how it scored."""
    parts = [f'<span class="id">{escape(identifier)}</span>', f'<span class="where">{escape(where)}</span>']
    if score:
        parts.append(f'<span class="score">{escape(score)}</span>')
    return "<li>" + " ".join(parts) + "</li>"


def history_item(trace: str, question: str, when: str, meta: str, chosen: bool = False) -> str:
    """One answer of the history: the question, and the time of it.

    The item is a link: the middle of the page shows that turn again when it
    is followed. The one that is shown now is marked.

    The line is short: the question and the time of it. What the answer cost
    and which road it took are in the title of the link — they are facts of
    one answer, and a wall of facts is a wall the reader has to climb.
    """
    mark = ' class="on"' if chosen else ""
    title = f"{question} · {meta}" if meta else question
    return (
        f'<li{mark}><a href="/?run={escape(quote(trace, safe=""))}" title="{escape(title)}">'
        f'<span class="q">{escape(question)}</span>'
        f'<span class="when">{escape(when)}</span>'
        "</a></li>"
    )


def piece(
    identifier: str,
    address: str = "",
    title: str = "",
    scores: Sequence[tuple[str, str]] = (),
    note: str = "",
) -> str:
    """One piece behind an answer: where it is, and how it scored.

    The address is shown by its name: the reader knows the name of the
    document, and the path of it is for the machine. The whole path is in the
    title of the name, for the reader who wants to know where the file is.

    A score that is not there is not shown: an empty field is not a value, and
    a zero would say the piece scored nothing when nobody asked the reranker.
    """
    parts = []
    if identifier:
        parts.append(f'<span class="id">{escape(identifier)}</span>')
    if address:
        parts.append(f'<span class="addr" title="{escape(address)}">{escape(Path(address).name)}</span>')
    if title:
        parts.append(f'<span class="title">{escape(title)}</span>')
    line = " ".join(parts)
    chips = "".join(f'<span class="chip score">{escape(label)} {escape(value)}</span>' for label, value in scores)
    if chips:
        line += f'<div class="scores">{chips}</div>'
    if note:
        line += f'<div class="note">{escape(note)}</div>'
    return "<li>" + line + "</li>"


def pieces_card(items: str, title: str, note: str = "") -> str:
    """The pieces behind an answer, and what their scores are."""
    if not items:
        return ""
    line = f'<h2>{escape(title)}</h2><ul class="pieces">{items}</ul>'
    if note:
        line += f'<p class="footnote">{escape(note)}</p>'
    return line


def card(body: str) -> str:
    """A card of the page: a panel of glass with the body of it in it."""
    return f'<section class="glass card">{body}</section>'


def turn(question: str, answer: str, notes: str = "", pieces: str = "") -> str:
    """One turn of the talk: the question, the answer, and what is behind it."""
    line = '<div class="turn">'
    if question:
        line += f'<div class="q">{escape(question)}</div>'
    if answer:
        line += f'<div class="answer">{escape(answer)}</div>'
    if notes:
        line += f'<div class="notes">{notes}</div>'
    if pieces:
        line += pieces
    return card(line + "</div>")


# ---- the page of the documents ----

DOCUMENTS_HEAD = Template(
    """<!doctype html>
<html lang="$lang">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>rag-agent</title>
<style>$style</style>
</head>
<body>
<main class="page wide">
  <div class="aurora"></div>
  <div class="sheet">
  <header class="glass head">
    <h1>rag-agent</h1>
    $collection
    <a href="/">$back_to_the_talk</a>
  </header>
  <div class="progress">
"""
)
"""The page of the documents, up to the place where the progress stands.

The page is written in two pieces: the head comes first, and the browser
paints it while the document is still being read. The progress is written
between the two pieces.
"""

DOCUMENTS_TAIL = Template(
    """
  </div>
  $notice

  <div class="docs">
    <div class="col left">
      $form
      $uploads
      $sources
    </div>
    $panes
  </div>
  </div>
</main>
</body>
</html>
"""
)
"""The page of the documents, from the notice to the end.

The notice is here and not in the head: what was not read of the document
is known only when the document has been read.
"""


@dataclass
class Documents:
    """What the page of the documents shows. Every field is a string, most of them HTML."""

    token: str = ""
    language: str = "en"
    collection: str = ""
    notice: str = ""
    form: str = ""
    original: str = ""
    parsed: str = ""
    uploads: str = ""
    sources: str = ""
    placeholders: dict[str, str] = field(default_factory=dict)
    """The words of the page, in the language of the page."""


def documents_head(view: Documents) -> str:
    """The head of the page of the documents: the glass, and the words above it.

    The page is sent in two pieces while the document is read: this is the
    first, and the browser paints it at once.
    """
    return DOCUMENTS_HEAD.substitute(
        style=STYLE,
        lang=escape(view.language),
        collection=view.collection,
        back_to_the_talk=escape(view.placeholders.get("back_to_the_talk", "back to the talk")),
    )


def documents_tail(view: Documents) -> str:
    """The tail of the page of the documents: the notice and the three columns.

    The columns are three and they are three from the first moment: the way
    in, the original, and the pieces. A document that is not chosen yet
    leaves its two columns waiting, so that the page does not change its
    shape under the user.

    The notice is here and not in the head: what was not read of the
    document is known only when the document has been read.
    """
    words = view.placeholders
    center = view.original or waiting(
        words.get("the_original", "the original"),
        words.get("the_original_waits", "the words of the document will be here"),
    )
    right = view.parsed or waiting(
        words.get("the_parsed", "the document after the cut"),
        words.get("the_parsed_waits", "the pieces of the document will be here"),
    )
    panes = f'<div class="col center">{center}</div><div class="col right">{right}</div>'
    return DOCUMENTS_TAIL.substitute(
        notice=view.notice,
        form=view.form,
        panes=panes,
        uploads=view.uploads,
        sources=view.sources,
    )


def render_documents(view: Documents) -> str:
    """The page of the documents: the glass, the same words, and the documents.

    The columns of the page are three and they are three from the first
    moment: the way in, the original, and the pieces. A document that is not
    chosen yet leaves its two columns waiting, so that the page does not
    change its shape under the user.
    """
    return documents_head(view) + documents_tail(view)


def progress_line(text: str) -> str:
    """A line of the progress of the parse: where the reader is now.

    The lines come one after the other while the document is read, and the
    page shows the newest one: the older ones stay in the page, but they are
    not seen.
    """
    return f'<div class="progress-line">{escape(text)}</div>'


def upload_form(token: str, words: dict[str, str], accept: str = "") -> str:
    """The three ways a document comes in: a file, a text, or a path.

    One form carries all three: the browser sends them the same way, and the
    server takes the first one that is there.

    The `accept` is the list of the kinds the agent reads: the browser offers
    only those files, so the user chooses a document that can be read instead
    of finding out afterwards that it cannot.
    """
    picker = f' accept="{escape(accept)}"' if accept else ""
    kinds = " ".join(part for part in accept.split(",") if part)
    note = ""
    if kinds:
        said = words.get("the_kinds_it_reads", "the agent reads these: {kinds}")
        note = f'<p class="footnote">{escape(said.format(kinds=kinds))}</p>'
    body = (
        f"<h2>{escape(words.get('bring_a_document', 'bring a document'))}</h2>"
        f'<form method="post" action="/documents" enctype="multipart/form-data">'
        f'<input type="hidden" name="token" value="{escape(token)}">'
        f'<div class="field"><label for="file">{escape(words.get("choose_a_file", "choose a file"))}</label>'
        f'<input type="file" id="file" name="file"{picker}>{note}</div>'
        f'<div class="field"><label for="text">{escape(words.get("paste_the_text", "paste the text"))}</label>'
        '<textarea id="text" name="text"></textarea></div>'
        f'<div class="field"><label for="path">{escape(words.get("the_path_of_the_file", "the path of a file"))}</label>'
        '<input type="text" id="path" name="path" placeholder="docs/DESIGN.md"></div>'
        f'<div class="field"><label for="name">{escape(words.get("the_name_of_the_document", "the name of the document"))}</label>'
        '<input type="text" id="name" name="name"></div>'
        f'<p><button type="submit">{escape(words.get("parse", "parse"))}</button></p>'
        "</form>"
    )
    return card(body)


def original(text: str, title: str) -> str:
    """The document as it was given: its words, one word after the other."""
    if not text:
        return ""
    body = f'<h2>{escape(title)}</h2><div class="raw">{escape(text)}</div>'
    return card(body)


def waiting(title: str, note: str) -> str:
    """A column that waits for its document: the heading stays, the body says so."""
    return card(f'<h2>{escape(title)}</h2><div class="empty">{escape(note)}</div>')


def cut(identifier: str, title: str, tokens: int, body: str, label: str) -> str:
    """One piece of a parsed document: its name, where it is, and its words."""
    parts = []
    if identifier:
        parts.append(f'<span class="id">{escape(identifier)}</span>')
    if title:
        parts.append(f'<span class="title">{escape(title)}</span>')
    if tokens:
        parts.append(f'<span class="chip score">{escape(label)} {escape(str(int(tokens)))}</span>')
    line = " ".join(parts)
    return f'<li>{line}<div class="body">{escape(body)}</div></li>'


def parsed(items: str, title: str, footer: str = "", action: str = "") -> str:
    """The document after the cut: the pieces it was cut into.

    The action is the way out of the page: the button that writes the
    document into the index, and the words of what it costs.
    """
    if not items:
        return ""
    body = f'<h2>{escape(title)}</h2><ul class="cut">{items}</ul>'
    if footer:
        body += f'<p class="footnote">{escape(footer)}</p>'
    if action:
        body += action
    return card(body)


def files(items: str, title: str) -> str:
    """The documents that are on the disk: the ones the user brought."""
    if not items:
        return ""
    return card(f'<h2>{escape(title)}</h2><ul class="files">{items}</ul>')


def ingest_form(token: str, source: str, label: str) -> str:
    """The button that writes a parsed document into the index.

    The button says what it costs: the embedding model is asked, and the
    model may have no price at all.
    """
    body = (
        f'<form method="post" action="/documents/ingest">'
        f'<input type="hidden" name="token" value="{escape(token)}">'
        f'<input type="hidden" name="source" value="{escape(source)}">'
        f'<button type="submit">{escape(label)}</button>'
        "</form>"
    )
    return body
