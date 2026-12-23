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
from dataclasses import dataclass, field
from string import Template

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
html, body { margin: 0; padding: 0; }
html { background: #eaf0f7; }
@media (prefers-color-scheme: dark) { html { background: #09090c; } }
body {
  min-height: 100vh;
  font: 16px/1.65 -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI",
        system-ui, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  color: var(--ink);
  background: transparent;
  -webkit-font-smoothing: antialiased;
}
.aurora {
  position: fixed;
  inset: 0;
  z-index: -1;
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
  max-width: 46rem;
  margin: 0 auto;
  padding: 2.2rem 1.1rem 4rem;
  display: flex;
  flex-direction: column;
  gap: 1.05rem;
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
.last {
  margin-top: .8rem;
  font-size: .85rem;
  color: var(--muted);
}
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
.role {
  display: grid;
  grid-template-columns: 7.5rem 1fr;
  gap: .35rem .9rem;
  align-items: center;
}
.role .label { font-size: .92rem; font-weight: 600; }
.role .note {
  grid-column: 2;
  font-size: .78rem;
  color: var(--muted);
}
@media (max-width: 34rem) {
  .role { grid-template-columns: 1fr; }
  .role .note { grid-column: 1; }
  .ask { flex-direction: column; }
}
.pieces {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: .5rem;
}
.pieces li {
  display: flex;
  gap: .6rem;
  align-items: baseline;
  flex-wrap: wrap;
  font-size: .89rem;
}
.pieces .id { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.pieces .where { color: var(--muted); }
.pieces .score { color: var(--muted); font-variant-numeric: tabular-nums; }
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
.cost {
  font-size: .82rem;
  color: var(--muted);
  text-align: center;
  font-variant-numeric: tabular-nums;
}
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
<div class="aurora"></div>
<main class="page">
  <header class="glass head">
    <h1>rag-agent</h1>
    $collection
  </header>

  <section class="glass card">
    <form class="ask" method="post" action="/">
      <input type="hidden" name="token" value="$token">
      <input type="hidden" name="before" value="$before">
      <input type="text" name="question" value="$question" placeholder="$placeholder" autofocus>
      <button type="submit">$ask</button>
    </form>
    $last
  </section>

  $answer
  $pieces

  <section class="glass card">
    <h2>$the_models</h2>
    <form method="post" action="/settings">
      <input type="hidden" name="token" value="$token">
      <div class="roles">
$roles
      </div>
      <p><button type="submit">$save</button></p>
    </form>
    $notice
  </section>

  <section class="glass card">
    <h2>$documents</h2>
    <ul class="sources">$sources</ul>
  </section>

  $cost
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
    answer: str = ""
    pieces: str = ""
    cost: str = ""
    roles: str = ""
    notice: str = ""
    sources: str = ""
    last: str = ""
    placeholders: dict[str, str] = field(default_factory=dict)
    """The words of the page, in the language of the page."""


def render(view: View) -> str:
    """The page: the glass, the form, the answer, and the models."""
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
        documents=escape(words.get("documents", "documents")),
        collection=view.collection,
        cost=view.cost,
        last=view.last,
        answer=view.answer,
        pieces=view.pieces,
        roles=view.roles,
        notice=view.notice,
        sources=view.sources,
    )


def option(value: str, label: str, chosen: bool = False) -> str:
    """One entry of a list of choices."""
    mark = " selected" if chosen else ""
    return f'<option value="{escape(value)}"{mark}>{escape(label)}</option>'


def role_row(role: str, options: str, note: str = "") -> str:
    """One role of the page: its name, its choices, and what is known of it."""
    line = (
        f'<div class="role"><label class="label">{escape(role)}</label><select name="{escape(role)}">{options}</select>'
    )
    if note:
        line += f'<div class="note">{note}</div>'
    return line + "</div>"


def note(text: str, kind: str = "") -> str:
    """A line of words under a thing: what was written, or what was not."""
    return f'<div class="notice {escape(kind)}">{text}</div>'


def chip(text: str, kind: str = "") -> str:
    """A small pill of words: a name, a mark, a number."""
    return f'<span class="chip {escape(kind)}">{text}</span>'


def item(identifier: str, where: str, score: str = "") -> str:
    """One piece behind the answer: its name, where it is, and how it scored."""
    parts = [f'<span class="id">{escape(identifier)}</span>', f'<span class="where">{escape(where)}</span>']
    if score:
        parts.append(f'<span class="score">{escape(score)}</span>')
    return "<li>" + " ".join(parts) + "</li>"
