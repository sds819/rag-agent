"""The page of the agent: the glass, the form, and what the last question brought.

The page is HTML written here, and there is **one** script in it: the page of
the documents watches the progress of a read over a stream, and watches the
writing of a document into the index behind a mask, and a stream is read by a
script and by nothing else. Every other page is HTML alone — the
server sends the page, the browser sends the question back, the server sends
the page again. A page that needs a script to be read is a page that a reader
without a script cannot read, and only the page of the documents asks for one.

This module knows nothing of the agent's types: it takes strings and gives
HTML. The server (`web.py`) knows the answer, the pieces and the models, and
turns them into the strings this module understands.

The glass is four things at once: a wall of colour behind, a blur on the
panel, a thin bright edge, and a soft shadow. Without the wall behind, the
blur has nothing to blur.
"""

from __future__ import annotations

import html
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from string import Template
from urllib.parse import quote

CITE = re.compile(r"\[([A-Za-z0-9_]{4,16})\]")
"""The shape of a citation in the words of an answer: a name in brackets."""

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
/* The talk is one scroll: the oldest turn at the top, the newest turn at
   the bottom, right against the question box. The column is reversed, so
   that the scroll opens on the newest turn — the one that is being written —
   and the words of it stay where the reader looks. */
.scroll { display: flex; flex-direction: column-reverse; gap: 1.05rem; }
.scroll > * { flex: 0 0 auto; }
/* The older turns are a column of their own, so that the words of the page
   are written in the order the talk was spoken. */
.talk { display: flex; flex-direction: column; gap: 1.05rem; }
.talk > * { flex: 0 0 auto; }
/* The newest turn is written last and stands first in the column: the answer
   grows into it, at the bottom of the scroll, where the reader looks. */
.newest {
  order: -1;
  display: flex;
  flex-direction: column;
  gap: .6rem;
}
.newest > * { flex: 0 0 auto; }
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
  /* The whole page scrolls on a narrow screen: the question box follows the
     reader down, so that the answer is always asked from the bottom. */
  .col.center > .ask-card { position: sticky; bottom: 0; z-index: 2; }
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
  * { transition: none !important; animation: none !important; }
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
/* One turn of the talk, the way a chat reads: the question is a bubble on
   the left, the answer is a bubble on the right, and the two stand one
   under the other. The bubbles are as wide as their words, so the eye
   goes down the page and finds the two sides of every turn. */
.turn { display: flex; flex-direction: column; gap: .5rem; align-items: stretch; }
.said { align-self: flex-start; max-width: 64%; min-width: 0; }
.told {
  align-self: flex-end;
  max-width: 84%;
  min-width: 0;
  padding: .7rem .95rem;
  border-radius: 16px 4px 16px 16px;
  background: rgba(122,122,140,.10);
  border: 1px solid var(--line);
}
.q {
  padding: .55rem .9rem;
  border-radius: 4px 16px 16px 16px;
  background: rgba(10,132,255,.16);
  border: 1px solid rgba(10,132,255,.32);
  font-size: .92rem;
  overflow-wrap: anywhere;
}
@media (max-width: 52rem) {
  .said, .told { max-width: 92%; }
}
/* The documents of a turn stand at its end: one line for each document,
   the name of it and after a colon the names of the pieces of it. */
.documents { margin-top: .95rem; }
.documents h2 { font-size: .84rem; margin: 0 0 .45rem; color: var(--muted); font-weight: 600; }
.documents-list {
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: .32rem;
}
.documents-list li { font-size: .84rem; display: flex; flex-wrap: wrap; gap: .2rem; align-items: baseline; }
.documents-list .addr { color: var(--ink); }
.documents-list .ids { color: var(--muted); }
.documents-list a { color: var(--ink); text-decoration: none; }
.documents-list a:hover { text-decoration: underline; }
/* The head of a card: what one may do with it, and the name of it.
   The two stand on lines of their own — the button on the first one, at the
   right, the name of the card on the second one, at the left. */
.card-head {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: .5rem;
  margin-bottom: .85rem;
}
.card-head h2 { margin: 0; }
/* A new conversation: the button of it is a link, because the page has no
   script — the server makes the talk, and the browser follows it. It stands
   first in the head of the card, at the right. */
.new-talk {
  order: -1;
  align-self: flex-end;
  font-size: .78rem;
  color: var(--ink);
  text-decoration: none;
  padding: .2rem .62rem;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--glass-strong);
  white-space: nowrap;
}
.new-talk:hover { filter: brightness(1.06); }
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
.footnote { margin: .65rem 0 0; font-size: .76rem; color: var(--muted); }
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
/* The messages of the page of the documents are a popup in the middle of the
   screen, over a mask: the reader sees the message and not the page, and the
   page does not move under it. The box of the messages is empty when there
   is nothing to say, and then the mask is not there either: the page is not
   held by a message that is not. */
.toasts {
  position: fixed;
  inset: 0;
  z-index: 15;
  display: none;
  align-items: center;
  justify-content: center;
  padding: 1rem;
  background: rgba(20,20,30,.26);
  -webkit-backdrop-filter: blur(3px);
  backdrop-filter: blur(3px);
}
.toasts:has(.notice, .progress-line, .ask) { display: flex; }
/* The mask dims the page and does not hold it: the reader may keep working
   under the message — the read of a long document can take minutes, and the
   page behind it is still theirs. The box of the message is the part that
   takes the clicks. */
.toasts { pointer-events: none; }
.toasts-box {
  pointer-events: auto;
  position: relative;
  width: min(34rem, 92vw);
  min-width: min(21rem, 90vw);
  max-height: 84vh;
  overflow-y: auto;
  padding: 1.15rem 1.25rem;
  border-radius: 18px;
  box-shadow: 0 20px 60px rgba(0,0,0,.34);
}
.toasts-box .progress { margin-top: 0; }
/* The box of the messages is three rows: the kind of the message on the left
   and the way out on the right, the words of the message under them — flush
   to the left, and they may take more than one line — and the ways of the
   message on the right, on a row of their own. */
.msg-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: .8rem;
}
.msg-about {
  font-size: .8rem;
  font-weight: 600;
  color: var(--muted);
}
.msg-body { margin-top: .6rem; }
.msg-acts {
  display: flex;
  justify-content: flex-end;
  gap: .55rem;
  margin-top: 1rem;
  flex-wrap: nowrap;
}
.msg-acts form { display: flex; gap: .55rem; flex-wrap: nowrap; }
.msg-acts a, .msg-acts button { white-space: nowrap; }
.toasts-box .notice {
  margin-top: 0;
  padding: 0;
  border: none;
  background: none;
  font-size: .92rem;
  text-align: left;
}
.toasts-box .notice + .progress { margin-top: .7rem; }
/* The question that asks whether a document is deleted is a warning, and it
   looks like one: the question is the first row of the box and it is in the
   colour of the bad, the name of the document is a chip under it, and the
   two ways stand on the right of the row of the actions — the one that
   keeps it and the one that takes it away. */
.toasts-box:has(.ask) { width: min(27rem, 92vw); }
.toasts-box:has(.ask) .msg-about {
  font-size: 1.06rem;
  font-weight: 640;
  color: var(--bad);
}
.toasts-box .ask { display: block; text-align: left; }
.toasts-box .ask .name {
  display: inline-block;
  padding: .28rem .75rem;
  border-radius: 999px;
  background: rgba(122,122,140,.14);
  border: 1px solid var(--line);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: .84rem;
  word-break: break-all;
}
.toasts-box .ask .what { margin: .6rem 0 0; font-size: .88rem; color: var(--muted); }
.toasts-box .ask .ways {
  display: flex;
  justify-content: flex-end;
  gap: .55rem;
}
.toasts-box .ask .ways .quiet {
  padding: .58rem 1.15rem;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: rgba(122,122,140,.13);
  color: var(--ink);
  text-decoration: none;
  font-weight: 600;
  font-size: .92rem;
}
.toasts-box .ask .ways .quiet:hover { background: rgba(122,122,140,.22); }
.toasts-box .ask .ways .danger {
  padding: .58rem 1.15rem;
  background: linear-gradient(180deg, #e0574f, var(--bad));
  box-shadow: 0 6px 18px rgba(198,47,39,.28);
}
.toasts-box .ask .ways .danger:disabled {
  filter: grayscale(.5);
  opacity: .55;
  box-shadow: none;
}
/* The work of the deletion is said in the row of the actions: the ring that
   turns stands before the button, and the words of it say what is going on.
   A reader without a script waits: the page is quiet and the work is done
   anyway. */
.working {
  display: inline-flex;
  align-items: center;
  gap: .45rem;
  font-size: .86rem;
  color: var(--muted);
}
.working[hidden] { display: none; }
.spin {
  width: .9rem;
  height: .9rem;
  border-radius: 999px;
  border: 2px solid var(--line);
  border-top-color: var(--bad);
  animation: spin .7s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }
/* The way out of the box is a button in the corner of the first row: the
   reader closes the box with it, and the words behind it go away. */
.toasts-close {
  flex: 0 0 auto;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 1.7rem;
  height: 1.7rem;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: rgba(122,122,140,.13);
  color: var(--muted);
  text-decoration: none;
  font-size: 1rem;
  line-height: 1;
}
.toasts-close:hover { background: rgba(122,122,140,.24); color: var(--ink); }
@media (max-width: 48rem) {
  .toasts-box { width: calc(100vw - 2rem); }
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
/* The card of the documents the user brought takes the room that is left in
   its column: the list of the documents is the tall part of the column, and
   it scrolls when there are more documents than the column can hold. */
.docs .col.left > .card.uploads {
  display: flex;
  flex-direction: column;
  flex: 1 1 auto;
  min-height: 0;
}
.docs .card.uploads > .files {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
}
/* The pages of the list of the documents: they stand under the list, and the
   page that is being read is a word and not a link. */
.docs .card.uploads > .pages {
  flex: 0 0 auto;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: .3rem;
  margin-top: .55rem;
  padding-top: .55rem;
  border-top: 1px solid var(--line);
  font-size: .8rem;
}
.pages .count { color: var(--muted); margin-right: .3rem; }
.pages .number {
  padding: .15rem .45rem;
  border-radius: 9px;
  border: 1px solid var(--line);
  color: var(--ink);
  text-decoration: none;
}
.pages .number:hover { background: var(--glass-strong); }
.pages .number.on { color: var(--accent); border-color: var(--accent); }
.pages .number.before, .pages .number.after { border: none; color: var(--accent); }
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
  /* The whole page scrolls on a narrow page: the card of the documents is as
     tall as the documents are, and the list of them does not scroll inside. */
  .docs .col.left > .card.uploads { flex: 0 0 auto; }
  .docs .card.uploads > .files { overflow: visible; }
}
.field { display: flex; flex-direction: column; gap: .3rem; margin-bottom: .85rem; }
/* The way in: the picker takes the line and the button stands at the bottom
   right of the card — the last thing the eye reaches. The label of the picker
   is quiet: the button of the browser already says what the picker is for,
   and the name of the chosen file stands beside it. */
.quiet {
  position: absolute;
  width: 1px;
  height: 1px;
  margin: -1px;
  padding: 0;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
.way-in { display: flex; flex-direction: column; }
.act { display: flex; justify-content: flex-end; margin-top: auto; }
.field label { font-size: .82rem; color: var(--muted); }
input[type=file] { font: inherit; font-size: .85rem; color: var(--muted); width: 100%; }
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
/* The mark of a document: a tick when it is in the index of the collection,
   a dash when it is not. The words of it are in the title of the mark. */
.files .mark { margin-left: .45rem; font-size: .9rem; color: var(--muted); }
.files .mark.on { color: var(--good); }
/* The way out of the list: a cross that asks first, and the file and the
   pieces of it go when the reader says yes. The words of it are in the
   title of the cross. */
.files .kill { margin-left: .45rem; font-size: .9rem; color: var(--bad); text-decoration: none; }
.files .kill:hover { text-decoration: underline; }
/* The mask over the page while a document is written into the index: the page
   does not move, and the reader watches the work instead of a blank page. */
.veil {
  position: fixed;
  inset: 0;
  z-index: 20;
  display: grid;
  place-items: center;
  background: rgba(20,20,30,.26);
  -webkit-backdrop-filter: blur(3px);
  backdrop-filter: blur(3px);
}
.veil[hidden] { display: none; }
.veil-card { min-width: 18rem; max-width: 26rem; padding: 1.4rem 1.5rem; text-align: center; }
.veil-card h2 { margin: 0 0 .85rem; font-size: 1rem; font-weight: 620; }
.bar { height: .45rem; border-radius: 999px; background: var(--glass-strong); overflow: hidden; }
.fill { height: 100%; width: 0; background: var(--accent); transition: width .25s ease; }
.veil-text { margin-top: .7rem; font-size: .84rem; color: var(--muted); min-height: 1.2rem; }
.veil-done { margin-top: .7rem; font-size: .86rem; }
.veil-close { margin-top: .9rem; }
/* A name of a piece is a link: the reader who doubts the answer follows it
   and sees the words behind the claim. */
.cite { color: var(--accent); text-decoration: none; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.cite:hover { text-decoration: underline; }
/* The page of a piece: the words of it, and the way out of it. */
.piece-scroll {
  flex: 1 1 auto;
  min-height: 0;
  overflow-y: auto;
  overflow-x: hidden;
  display: flex;
  flex-direction: column;
  gap: 1rem;
}
.piece-scroll > * { flex: 0 0 auto; }
.piece-meta { display: flex; flex-wrap: wrap; gap: .5rem; align-items: baseline; margin: .3rem 0 .6rem; }
.piece-meta .id { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: .8rem; }
.piece-meta .title { color: var(--muted); font-size: .85rem; }
.piece-meta .addr { color: var(--muted); font-size: .85rem; }
.way { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .8rem; }
.way a {
  padding: .35rem .7rem;
  border-radius: 12px;
  border: 1px solid var(--line);
  background: var(--glass-strong);
  color: var(--ink);
  text-decoration: none;
  font-size: .85rem;
}
.way a:hover { border-color: var(--accent); color: var(--accent); }
.cut li.on { background: rgba(10,132,255,.12); border-radius: 10px; padding-left: .5rem; padding-right: .5rem; }
.cut li.on .id { color: var(--accent); }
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
    <a class="language" href="/?lang=$other_language_code">$the_other_language</a>
  </header>

  <div class="layout">
    <div class="col left">
      <section class="glass card">
        <div class="card-head">
          <h2>$the_history</h2>
          <a class="new-talk" href="/?new=1">+ $the_new_conversation</a>
        </div>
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

      $state
    </div>

    <div class="col center">
      <div class="scroll">
        <div class="talk">
          $conversation
        </div>
        <div class="newest">
          $answer
          $cost
        </div>
      </div>

      <section class="glass card ask-card">
        $notice
        <form class="ask" method="post" action="/#latest">
          <input type="hidden" name="token" value="$token">
          <input type="hidden" name="before" value="$before">
          <input type="text" name="question" value="$question" placeholder="$placeholder" autofocus>
          <button type="submit">$ask</button>
        </form>
      </section>
    </div>
  </div>
  </div>
</main>
</body>
</html>
"""
)

_HEAD, _TAIL = TEMPLATE.template.split("$answer")
"""The page in two: the part before the answer, and the part after it.

The answer of the model comes in pieces, and the page is written while it
comes. The page is therefore cut in two: the head of it goes out first, and
the answer is written between the two halves.
"""


def escape(text: str) -> str:
    """The text of the user, as the browser may show it."""
    return html.escape(str(text), quote=True)


def piece_link(name: str, label: str = "", title: str = "") -> str:
    """The name of a piece, as a link to the piece itself.

    The link is the way to the words behind a claim: the reader doubts the
    answer and wants to see the place it came from. The title says where in
    the document the piece is, and what it scored.
    """
    said = escape(label or str(name))
    told = f' title="{escape(title)}"' if title else ""
    return f'<a class="cite" href="/piece/{escape(quote(str(name), safe=""))}"{told}>{said}</a>'


def document_link(source: str, label: str = "") -> str:
    """The name of a document, as a link to the page of the document.

    The page of the document shows the words of it and the pieces it was cut
    into: it is where the reader goes when a piece is not enough. The name
    is what the reader knows, and the whole path is in the title of it.
    """
    said = escape(label or Path(str(source)).name)
    return (
        f'<a href="/documents?document={escape(quote(str(source), safe=""))}" title="{escape(str(source))}">{said}</a>'
    )


def cited(text: str, names: Collection[str] = ()) -> str:
    """The words of an answer, with the names that are pieces turned into links.

    The text is escaped first and the names are turned into links after: the
    words of the user are never a link, and a name that is not a piece of the
    index stays the words it was — a name the model made up points at
    nothing.

    The brackets of a name stay: the reader sees where one name ends and
    the next begins, and the names that point at nothing are said the same
    way as the ones that point at something.
    """
    out = escape(text)
    known = {str(name) for name in names}
    if not known:
        return out
    return CITE.sub(
        lambda match: piece_link(match.group(1), f"[{match.group(1)}]") if match.group(1) in known else match.group(0),
        out,
    )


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
    history: str = ""
    """The list of the answers that were given: the rail of the page."""
    placeholders: dict[str, str] = field(default_factory=dict)
    """The words of the page, in the language of the page."""


def _fields(view: View, answer: str = "", cost: str = "") -> dict[str, str]:
    """The words of the page, filled in: every hole of the template."""
    words = view.placeholders
    return {
        "style": STYLE,
        "lang": escape(view.language),
        "token": escape(view.token),
        "question": escape(view.question),
        "before": escape(view.before),
        "placeholder": escape(words.get("question", "ask a question")),
        "ask": escape(words.get("ask", "ask")),
        "save": escape(words.get("save", "save")),
        "the_models": escape(words.get("the_models_of_the_page", "the models of the page")),
        "the_history": escape(words.get("the_history", "the history of the answers")),
        "the_new_conversation": escape(words.get("the_new_conversation", "a new conversation")),
        "the_documents_page": escape(words.get("the_documents_page", "the documents")),
        "the_other_language": escape(words.get("the_other_language", "中文")),
        "other_language_code": "en" if view.language == "zh" else "zh",
        "collection": view.collection,
        "session": view.session,
        "cost": f'<div class="cost">{cost}</div>' if cost else "",
        "state": view.state,
        "answer": answer,
        "conversation": view.conversation,
        "history": view.history,
        "roles": view.roles,
        "models_note": view.models_note,
        "notice": view.notice,
    }


def render(view: View) -> str:
    """The page: the glass, the rail of the state, and the talk."""
    return TEMPLATE.substitute(**_fields(view, view.answer, view.cost))


def head(view: View) -> str:
    """The page without the answer of it.

    The answer of the model comes in pieces, and the page is written while it
    comes: the head of the page goes out first and the browser paints it at
    once, and the answer is written into the place it left open.
    """
    return Template(_HEAD).substitute(**_fields(view))


def tail(view: View) -> str:
    """The end of the page: what the answer cost, and the rest of the page."""
    return Template(_TAIL).substitute(**_fields(view, cost=view.cost))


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
    """One conversation of the history: the question it began with, and the time.

    The item is a link: the middle of the page shows that conversation again
    when it is followed. The one that is shown now is marked.

    The line is short: the question and the time of it. How many questions
    it holds and which conversation it is are in the title of the link — they
    are facts of one conversation, and a wall of facts is a wall the reader
    has to climb.
    """
    mark = ' class="on"' if chosen else ""
    title = f"{question} · {meta}" if meta else question
    return (
        f'<li{mark}><a href="/?series={escape(quote(trace, safe=""))}" title="{escape(title)}">'
        f'<span class="q">{escape(question)}</span>'
        f'<span class="when">{escape(when)}</span>'
        "</a></li>"
    )


def card(body: str, kind: str = "") -> str:
    """A card of the page: a panel of glass with the body of it in it.

    The kind is a name of its own, so that a card the page knows about can be
    told from the others: the card of the documents the user brought takes
    the room that is left in its column.
    """
    name = f" {escape(kind)}" if kind else ""
    return f'<section class="glass card{name}">{body}</section>'


def document_line(source: str, pieces: Sequence[tuple[str, str]]) -> str:
    """One document of a turn: its name, and after a colon the names of its pieces.

    A turn needed several pieces of the same document, and they are one
    line: the name of the document, a colon, and the names of the pieces.
    The name of the document is a link to its page, and the name of a piece
    is a link to the piece itself.
    """
    said = document_link(source, Path(str(source)).name)
    names = ", ".join(piece_link(name, "", title) for name, title in pieces)
    return f'<li><span class="addr">{said}</span>: <span class="ids">{names}</span></li>'


def documents_of(
    documents: Sequence[tuple[str, Sequence[tuple[str, str]]]],
    label: str = "",
    note: str = "",
) -> str:
    """The documents a turn needed, one line each, at the end of the turn.

    A document is not a thing of the page but of the answer that needed it:
    the documents of the index are not listed once for the whole page, they
    stand at the end of the turn they belong to. One document is one line:
    its name, and after a colon the names of the pieces of it that the turn
    used. The reader sees which book the answer came from, and which words
    of it, without a list that takes the room of the answer.
    """
    if not documents:
        return ""
    lines = "".join(document_line(source, pieces) for source, pieces in documents)
    said = f"<h2>{escape(label)}</h2>" if label else ""
    tail = f'<p class="footnote">{escape(note)}</p>' if note else ""
    return f'<div class="documents">{said}<ul class="documents-list">{lines}</ul>{tail}</div>'


def turn_open(question: str, anchor: str = "") -> str:
    """The beginning of a turn of the talk: the question on the left.

    A turn is written in two parts, because the answer of the model comes in
    pieces and the page is written while it comes: the beginning of the turn
    goes out first, and the answer is written into it as it arrives. The end
    of the turn — the marks of it and the documents it needed — follows when
    the answer is whole.
    """
    mark = f' id="{escape(anchor)}"' if anchor else ""
    line = f'<section class="glass card"><div class="turn"{mark}>'
    if question:
        line += f'<div class="said"><div class="q">{escape(question)}</div></div>'
    return line + '<div class="told"><div class="answer">'


def turn_close(notes: str = "", documents: str = "") -> str:
    """The end of a turn of the talk: the marks of it and its documents.

    The words of the answer stand before this, in the place the beginning of
    the turn left open.
    """
    told = ""
    if notes:
        told += f'<div class="notes">{notes}</div>'
    if documents:
        told += documents
    return f"</div>{told}</div></div></section>"


def turn(
    question: str,
    answer: str,
    notes: str = "",
    documents: str = "",
    names: Sequence[str] = (),
    anchor: str = "",
) -> str:
    """One turn of the talk: the question on the left, the answer on the right.

    The names are the pieces of the index the answer points at: they are
    turned into links, so that the reader can go and see the words behind a
    claim. A name that is not a piece stays the words it was.

    The documents of the turn stand at its end: the answer needed them, and
    they belong to it and not to the page.
    """
    if not (answer or notes or documents):
        """A turn with nothing in it says nothing: there is no bubble to show."""
        mark = f' id="{escape(anchor)}"' if anchor else ""
        said = f'<div class="said"><div class="q">{escape(question)}</div></div>' if question else ""
        return card(f'<div class="turn"{mark}>{said}</div>')
    return turn_open(question, anchor) + cited(answer, names) + turn_close(notes, documents)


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
<body data-watch="$watch" data-document="$document" data-header="$header">
<main class="page wide">
  <div class="aurora"></div>
  <div class="sheet">
  <header class="glass head">
    <h1>rag-agent</h1>
    $collection
    <a href="/">$back_to_the_talk</a>
    <a class="language" href="/documents?lang=$other_language_code">$the_other_language</a>
  </header>
  <div class="toasts"><div class="toasts-box glass">
  <div class="msg-head"><span class="msg-about">$about</span>$close</div>
  <div class="msg-body"><div class="progress">$progress
"""
)
"""The page of the documents, up to the place where the progress stands.

The page is written in two pieces: the head comes first, and the browser
paints it while the document is still being read. The progress is written
between the two pieces.

The messages of the page are a popup in the middle of the screen, over a
mask: the box of them is opened here and closed at the end of the page,
and the progress and the notice stand in it. The box is three rows — the
kind of the message and the way out, the words of the message, and the ways
of the message. The mask is there only when there is something to say.

The page does not ask for itself again: the read says where it is over a
stream, and the script at the end of the page writes it into the box above.
"""

DOCUMENTS_TAIL = Template(
    """
      </div>
      $notice
      </div>
      $acts
    </div>
  </div>

  <div class="docs">
    <div class="col left">
      $form
      $uploads
    </div>
    $panes
  </div>
  </div>
</main>
$veil
$watch
</body>
</html>
"""
)
"""The page of the documents, from the notice to the end.

The notice is here and not in the head: what was not read of the document
is known only when the document has been read. The ways of the message
stand under it, on the right: they are the actions of the reader, and they
are the last row of the box.

The mask and the script are at the end of the page: they look for the things
they work on, and those things are there by then.
"""


@dataclass
class Documents:
    """What the page of the documents shows. Every field is a string, most of them HTML."""

    token: str = ""
    language: str = "en"
    collection: str = ""
    notice: str = ""
    about: str = ""
    """The kind of the message: what the box of the messages is about."""
    acts: str = ""
    """The ways of the message: the actions of the reader, on the right."""
    form: str = ""
    original: str = ""
    parsed: str = ""
    uploads: str = ""
    watch: str = ""
    """The address of the stream of the progress, when a document is read."""
    document: str = ""
    """The name of the document the page is about: the page asks for it again."""
    header: str = ""
    """The header that carries the name of the document: not in the address."""
    progress: str = ""
    """The last line of the progress of the read."""
    close: str = ""
    """The address of the page without its messages: the way out of the box."""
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
        progress=view.progress,
        watch=escape(view.watch),
        document=escape(view.document),
        header=escape(view.header),
        about=escape(view.about),
        close=close_of_the_box(view.close, view.placeholders),
        back_to_the_talk=escape(view.placeholders.get("back_to_the_talk", "back to the talk")),
        the_other_language=escape(view.placeholders.get("the_other_language", "中文")),
        other_language_code="en" if view.language == "zh" else "zh",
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
    acts = f'<div class="msg-acts">{view.acts}</div>' if view.acts else ""
    return DOCUMENTS_TAIL.substitute(
        notice=view.notice,
        acts=acts,
        form=view.form,
        panes=panes,
        uploads=view.uploads,
        veil=veil(view.placeholders),
        watch=page_script(view.watch),
    )


def page_script(watch: str) -> str:
    """The one script of the page of the documents.

    It keeps the reader where they are. It watches the progress of a read
    over a stream and writes the newest line into the box of it; when the
    read is over it asks for the page again — once, and not every two
    seconds — and it takes only the parts that changed: the words of the
    document, the pieces it was cut into, and the list of the documents.
    The address of the stream comes with the new page: the server says
    where the read is, and the page watches it there — the body of the page
    carries it, so it is taken from the page that is new. The name of the
    document comes with it too: the page asks for that document again, and
    the words of it come back to the reader.

    The name of a document does not go into the address of the reader: it
    travels in a request, in the header the server named, and only the parts
    of the page that change are swapped — the two columns of the document
    and the message. The address of the reader stays the address of the
    reader, and the page is not drawn again.

    It brings a document in, it asks whether a document is deleted and it
    deletes it, and it writes a document into the index behind a mask.

    None of that moves the address of the page: the reader sees the same
    address before and after, and a refresh does not bring the document in
    again.

    The words of the page are the words of the server: the script writes them
    into the page and writes none of its own. The line of the progress is
    written as text and not as markup: what the reader of the document says
    is not markup of the page.
    """
    return (
        "<script>"
        "(function(){"
        "var quiet=false;"
        "var stream=null;"
        "function swap(selector,other){"
        "var mine=document.querySelector(selector);"
        "if(!mine||!other){return;}"
        "var nodes=[];"
        "other.childNodes.forEach(function(node){nodes.push(document.importNode(node,true));});"
        "mine.replaceChildren.apply(mine,nodes);"
        "}"
        "function refresh(html){"
        "var doc=new DOMParser().parseFromString(html,'text/html');"
        "swap('.col.left',doc.querySelector('.col.left'));"
        "swap('.col.center',doc.querySelector('.col.center'));"
        "swap('.col.right',doc.querySelector('.col.right'));"
        "if(!quiet){swap('.toasts',doc.querySelector('.toasts'));}"
        "carry(doc);"
        "listen();"
        "}"
        "function carry(doc){"
        "var body=doc.body;"
        "if(!body){return;}"
        "var watch=body.getAttribute('data-watch')||'';"
        "if(watch!==document.body.getAttribute('data-watch')){"
        "document.body.setAttribute('data-watch',watch);"
        "}"
        "var name=body.getAttribute('data-document')||'';"
        "if(name!==document.body.getAttribute('data-document')){"
        "document.body.setAttribute('data-document',name);"
        "}"
        "}"
        "function ask(){"
        "var name=document.body.getAttribute('data-document')||'';"
        "var url=name?('/documents?document='+encodeURIComponent(name)):location.href;"
        "return fetch(url).then(function(response){return response.text();}).then(refresh).catch(function(){});"
        "}"
        "function listen(){"
        "var url=document.body.getAttribute('data-watch')||'';"
        "if(!url){return;}"
        "if(stream){stream.close();stream=null;}"
        "stream=new EventSource(url);"
        "stream.onmessage=function(event){"
        'if(event.data==="done"){stream.close();stream=null;ask();return;}'
        "var line=document.createElement('div');"
        "line.className='progress-line';"
        "line.textContent=event.data;"
        "var box=document.querySelector('.progress');"
        "if(box){box.replaceChildren(line);}"
        "};"
        "}"
        "function post(form,event){"
        "event.preventDefault();"
        "fetch(form.action,{method:'POST',body:new FormData(form)})"
        ".then(function(response){return response.text();})"
        ".then(refresh)"
        ".catch(function(){});"
        "}"
        "function shut_box(){"
        "var toasts=document.querySelector('.toasts');"
        "if(toasts){toasts.style.display='none';}"
        "}"
        "function remove(form,event){"
        "event.preventDefault();"
        "var working=form.querySelector('.working');"
        "var button=form.querySelector('.danger');"
        "var keep=form.querySelector('.quiet');"
        "if(working){working.hidden=false;}"
        "if(button){button.disabled=true;}"
        "if(keep){keep.hidden=true;}"
        "fetch(form.action,{method:'POST',body:new FormData(form)})"
        ".then(function(response){return response.text();})"
        ".then(function(html){"
        "var doc=new DOMParser().parseFromString(html,'text/html');"
        "swap('.col.left',doc.querySelector('.col.left'));"
        "swap('.col.center',doc.querySelector('.col.center'));"
        "swap('.col.right',doc.querySelector('.col.right'));"
        "shut_box();"
        "})"
        ".catch(function(){});"
        "}"
        "function question(name){"
        "fetch('/documents/delete',{headers:header(name)})."
        "then(function(response){return response.text();}).then(function(html){"
        "var doc=new DOMParser().parseFromString(html,'text/html');"
        "swap('.toasts-box',doc.querySelector('.toasts-box'));"
        "var toasts=document.querySelector('.toasts');"
        "if(toasts){toasts.style.display='';}"
        "}).catch(function(){});"
        "}"
        "function header(name){"
        "var key=document.body.getAttribute('data-header')||'';"
        "var headers={};"
        "if(key){headers[key]=encodeURIComponent(name);}"
        "return headers;"
        "}"
        "function open(name){"
        "fetch('/documents',{headers:header(name)})."
        "then(function(response){return response.text();}).then(function(html){"
        "var doc=new DOMParser().parseFromString(html,'text/html');"
        "swap('.col.center',doc.querySelector('.col.center'));"
        "swap('.col.right',doc.querySelector('.col.right'));"
        "if(!quiet){swap('.toasts',doc.querySelector('.toasts'));}"
        "carry(doc);"
        "listen();"
        "}).catch(function(){});"
        "}"
        "document.addEventListener('click',function(event){"
        "var target=event.target;"
        "if(!target||!target.closest){return;}"
        "var shut=target.closest('.toasts-close');"
        "if(shut){"
        "event.preventDefault();"
        "quiet=true;"
        "shut_box();"
        "return;"
        "}"
        "var kill=target.closest('.kill');"
        "if(kill){event.preventDefault();question(kill.getAttribute('data-name'));return;}"
        "var name=target.closest('[data-name]');"
        "if(name){event.preventDefault();open(name.getAttribute('data-name'));return;}"
        "});"
        "document.addEventListener('submit',function(event){"
        "var form=event.target;"
        "if(!form||!form.classList){return;}"
        "if(form.classList.contains('way-in')){post(form,event);return;}"
        "if(form.classList.contains('delete')){remove(form,event);return;}"
        "if(form.classList.contains('ingest')){intoTheIndex(form,event);return;}"
        "});"
        "function intoTheIndex(form,event){"
        "event.preventDefault();"
        "var veil=document.querySelector('.veil');"
        "if(!veil){return;}"
        'var said=veil.querySelector(".veil-text");'
        'var fill=veil.querySelector(".fill");'
        'var done=veil.querySelector(".veil-done");'
        'var close=veil.querySelector(".veil-close");'
        'var tick=veil.getAttribute("data-tick")||"";'
        "close.addEventListener('click',function(){veil.hidden=true;});"
        "veil.hidden=false;"
        "done.hidden=true;"
        "fill.style.width='0%';"
        "function show(html){"
        'var doc=new DOMParser().parseFromString(html,"text/html");'
        'var lines=doc.querySelectorAll(".progress-line");'
        "if(lines.length){"
        "var last=lines[lines.length-1];"
        "said.textContent=last.textContent;"
        'var all=Number(last.getAttribute("data-total")||0);'
        'var now=Number(last.getAttribute("data-done")||0);'
        "if(all>0){fill.style.width=(100*now/all)+'%';}"
        "}"
        'var notices=doc.querySelectorAll(".notice");'
        "if(notices.length){"
        "var notice=notices[notices.length-1];"
        "done.textContent=notice.textContent;"
        "done.hidden=false;"
        "}"
        "}"
        "function mark(){"
        "var source=form.querySelector('input[name=source]').value;"
        'var name=source.split("/").pop();'
        'var items=document.querySelectorAll(".files li");'
        "for(var i=0;i<items.length;i++){"
        'var link=items[i].querySelector("a");'
        'if(!link||link.getAttribute("href").indexOf(encodeURIComponent(name))<0){continue;}'
        'var mark=items[i].querySelector(".mark");'
        "if(!mark){continue;}"
        'mark.className="mark on";'
        'mark.textContent="☑";'
        "mark.title=tick;"
        "}"
        "}"
        "fetch(form.action,{method:'POST',body:new FormData(form)})"
        ".then(function(response){"
        "if(!response.body){return response.text().then(show);}"
        "var reader=response.body.getReader();"
        "var decoder=new TextDecoder();"
        "var html='';"
        "function pump(){"
        "return reader.read().then(function(step){"
        "if(step.done){mark();return;}"
        "html+=decoder.decode(step.value,{stream:true});"
        "show(html);"
        "return pump();"
        "});"
        "}"
        "return pump();"
        "})"
        ".catch(function(error){said.textContent=String(error);});"
        "}"
        "listen();"
        "})();"
        "</script>"
    )


def render_documents(view: Documents) -> str:
    """The page of the documents: the glass, the same words, and the documents.

    The columns of the page are three and they are three from the first
    moment: the way in, the original, and the pieces. A document that is not
    chosen yet leaves its two columns waiting, so that the page does not
    change its shape under the user.
    """
    return documents_head(view) + documents_tail(view)


def progress_line(text: str, done: int = 0, total: int = 0) -> str:
    """A line of the progress of the parse: where the reader is now.

    The lines come one after the other while the document is read, and the
    page shows the newest one: the older ones stay in the page, but they are
    not seen.

    The numbers of the work are in the line as attributes, so that a script
    can draw a bar of them without reading the words: the words are in the
    language of the reader, the numbers are the same in every language.
    """
    numbers = f' data-done="{int(done)}" data-total="{int(total)}"' if total else ""
    return f'<div class="progress-line"{numbers}>{escape(text)}</div>'


def upload_form(token: str, words: dict[str, str], accept: str = "", action: str = "/documents") -> str:
    """The way a document comes in: a file, and the button that reads it.

    One box, one button: the reader brings a file, and the agent reads it.
    The picker takes the line and the button stands at the bottom right of
    the card — the last thing the eye reaches. The label of the picker is
    quiet: the button of the browser already says what the picker is for,
    and the name of the file the browser has chosen stands beside it.

    The other ways in — a text that was pasted, the path of a file of this
    machine — are gone from the page: the picker of the browser reaches
    every file of the disk anyway, and a name is what the file already has.

    The `accept` is the list of the kinds the agent reads: the browser offers
    only those files, so the user chooses a document that can be read instead
    of finding out afterwards that it cannot. The picker is the boundary.

    The form goes to the page it stands on: the address of the reader does
    not move when a document comes in.
    """
    picker = f' accept="{escape(accept)}"' if accept else ""
    body = (
        f"<h2>{escape(words.get('bring_a_document', 'bring a document'))}</h2>"
        f'<form class="way-in" method="post" action="{escape(action)}" enctype="multipart/form-data">'
        f'<input type="hidden" name="token" value="{escape(token)}">'
        f'<div class="field"><label class="quiet" for="file">{escape(words.get("the_document", "the document"))}</label>'
        f'<input type="file" id="file" name="file"{picker}></div>'
        f'<div class="act"><button type="submit">{escape(words.get("parse", "parse"))}</button></div>'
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


def cut(identifier: str, title: str, tokens: int, body: str, label: str, on: bool = False) -> str:
    """One piece of a parsed document: its name, where it is, and its words.

    The piece carries its name as an anchor: the reader who comes from a
    citation lands on the piece that was asked for, and it is marked among
    the others.
    """
    parts = []
    if identifier:
        parts.append(f'<span class="id">{escape(identifier)}</span>')
    if title:
        parts.append(f'<span class="title">{escape(title)}</span>')
    if tokens:
        parts.append(f'<span class="chip score">{escape(label)} {escape(str(int(tokens)))}</span>')
    line = " ".join(parts)
    mark = ' class="on"' if on else ""
    anchor = f' id="piece-{escape(identifier)}"' if identifier else ""
    return f'<li{mark}{anchor}>{line}<div class="body">{escape(body)}</div></li>'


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


def files(items: str, title: str, pages: str = "") -> str:
    """The documents that are on the disk: the ones the user brought.

    The card takes the room that is left in the column of it: the list of the
    documents is the tall part of the column, and it scrolls when there are
    more documents than the column can hold. The pages of the list are under
    it: ten documents at a time, the newest first.
    """
    if not items:
        return ""
    return card(f'<h2>{escape(title)}</h2><ul class="files">{items}</ul>{pages}', "uploads")


def pages_of_the_list(current: int, total: int, links: dict[int, str], said: dict[str, str]) -> str:
    """The pages of the list of the documents: ten at a time, the newest first.

    The reader walks the list a page at a time: the page before, the page
    after, and the numbers of the pages in between. The page that is being
    read is not a link: it is where the reader is.

    The numbers are a window and not the whole list: a long list would be a
    long row of numbers, and the way forward is the way forward and the way
    back.
    """
    if total <= 1:
        return ""
    before = escape(said.get("the_page_before", "the page before"))
    after = escape(said.get("the_next_page", "the next page"))
    count = escape(said.get("the_page_of_the_list", "page {n} of {m}").format(n=current, m=total))
    rows = [f'<span class="count">{count}</span>']
    if current > 1:
        rows.append(f'<a class="number before" href="{escape(links[current - 1])}">{before}</a>')
    start = max(1, min(current - 4, total - 8))
    end = min(total, start + 8)
    for number in range(start, end + 1):
        if number == current:
            rows.append(f'<span class="number on">{number}</span>')
        else:
            rows.append(f'<a class="number" href="{escape(links[number])}">{number}</a>')
    if current < total:
        rows.append(f'<a class="number after" href="{escape(links[current + 1])}">{after}</a>')
    return f'<div class="pages">{"".join(rows)}</div>'


def mark(indexed: bool, said: dict[str, str]) -> str:
    """The state of a document in the index: a tick, or a dash.

    The tick says that the document is in the index and the dash says that it
    is not. The words of it are in the title of the mark, so that the mark
    says what it is and not only how it looks.
    """
    if indexed:
        said_word = said.get("in_the_index", "in the index")
        return f'<span class="mark on" title="{escape(said_word)}">☑</span>'
    said_word = said.get("not_in_the_index", "not in the index")
    return f'<span class="mark" title="{escape(said_word)}">-</span>'


def ingest_form(token: str, source: str, label: str, action: str = "/documents") -> str:
    """The button that writes a parsed document into the index.

    The button says what it costs: the embedding model is asked, and the
    model may have no price at all.

    The button stands at the bottom right of the card: it is the last thing
    the reader does with a document, and the eye goes there last. The form
    carries a name of its own, so that the script of the page knows which
    form is the one that writes a document into the index.

    The form goes to the page it stands on: the address of the reader does
    not move when the document goes into the index.
    """
    body = (
        f'<form class="ingest" method="post" action="{escape(action)}">'
        f'<input type="hidden" name="token" value="{escape(token)}">'
        f'<input type="hidden" name="source" value="{escape(source)}">'
        f'<input type="hidden" name="ingest" value="1">'
        f'<button type="submit">{escape(label)}</button>'
        "</form>"
    )
    return f'<div class="act">{body}</div>'


def delete_form(
    token: str,
    name: str,
    said: dict[str, str],
    back: str = "",
    action: str = "/documents",
    link: bool = False,
) -> tuple[str, str]:
    """The question that asks whether a document is deleted.

    Two parts, and they stand in two rows of the box of the messages: the
    name of the document — and what goes away with it — and the two ways out
    of it, which stand on the right of the row of the actions.

    The question itself is the first row of the box: the server says it
    there, and the page only writes it down.

    The work of the deletion is said in the row of the actions: the ring
    that turns and the words of it stand before the button, so that the
    reader sees that the work is going on. The script shows them; a reader
    without a script waits, and the work is done anyway.

    The deletion takes two things away: the file the user brought, and the
    pieces of it in the index. The question says both, the name of the
    document stands under it, and the two ways stand side by side: the one
    that keeps it and the one that takes it away. The button is the only
    way to say yes — the page has no script, so the reader is asked.

    A link is asked about in its own words: the link goes and its pieces go
    with it, and the file it points at is the one of the reader and is left
    alone.

    The name of the document is in the form and in the address, and the
    token of the page is with it: the deletion comes from the page of the
    user and not from anywhere.
    """
    what = escape(
        said.get(
            "the_link_goes_and_its_pieces_leave" if link else "the_file_goes_and_its_pieces_leave",
            "the file goes",
        )
    )
    yes = escape(said.get("delete_it", "delete it"))
    no = escape(said.get("keep_it", "keep it"))
    working = escape(said.get("the_document_is_being_deleted", "the document is being deleted"))
    body = f'<div class="ask"><div class="name">{escape(name)}</div><p class="what">{what}</p></div>'
    ways = (
        f'<form class="delete" method="post" action="{escape(action)}">'
        f'<input type="hidden" name="token" value="{escape(token)}">'
        f'<input type="hidden" name="document" value="{escape(name)}">'
        f'<input type="hidden" name="delete" value="1">'
        '<span class="working" hidden><span class="spin" aria-hidden="true"></span>'
        f"{working}</span>"
        '<div class="ways">'
        f'<a class="quiet" href="{escape(back or "/documents")}">{no}</a>'
        f'<button type="submit" class="danger">{yes}</button>'
        "</div>"
        "</form>"
    )
    return body, ways


def close_of_the_box(url: str, said: dict[str, str]) -> str:
    """The way out of the box of the messages: a button that leaves the words behind.

    The reader closes the box with it: the page comes back with the same
    document and without the message that was said. The button is a sign and
    not a word — the reader knows it — and the word of it is in the title,
    for the reader who reads the titles. With a script it shuts the box in
    place; without one it is a link, and the page has no script for the
    reader who has none.
    """
    if not url:
        return ""
    word = escape(said.get("close", "close"))
    return f'<a class="toasts-close" href="{escape(url)}" title="{word}" aria-label="{word}">×</a>'


def veil(said: dict[str, str]) -> str:
    """The mask over the page while a document is written into the index.

    The mask says what is going on and shows how far it is: the page does
    not move, and the reader watches the work instead of a blank page.

    The words of the tick are in the mask as well: the script marks the
    document as indexed when the work is over, and the mark of a document is
    a word of the page like any other.
    """
    title = escape(said.get("the_document_goes_into_the_index", "the document goes into the index"))
    close = escape(said.get("close", "close"))
    tick = escape(said.get("in_the_index", "in the index"))
    return (
        f'<div class="veil" hidden data-tick="{tick}">'
        '<div class="veil-card glass">'
        f"<h2>{title}</h2>"
        '<div class="bar"><div class="fill"></div></div>'
        '<div class="veil-text"></div>'
        '<div class="veil-done" hidden></div>'
        f'<button type="button" class="veil-close">{close}</button>'
        "</div></div>"
    )


# ---- the page of a piece ----

PIECE_HEAD = Template(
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
    <a href="/">$back_to_the_talk</a>
  </header>
  <div class="piece-scroll">
    $body
  </div>
  </div>
</main>
</body>
</html>
"""
)
"""The page of a piece: the words behind a claim, and the way out of it.

The page is a page of its own and not a column of the talk: the reader who
doubles on a citation wants to look at something, and the talk would push
it out of the way.
"""


@dataclass
class PieceView:
    """What the page of a piece shows. Every field is a string, most of them HTML."""

    name: str = ""
    """The name of the piece: the name the answer gave it."""
    source: str = ""
    """Where the piece came from: the path of the document."""
    title: str = ""
    """The section of the document the piece is in."""
    text: str = ""
    """The words of the piece: the snapshot of the place the claim came from."""
    before: str = ""
    """The piece before it: the words that came before."""
    after: str = ""
    """The piece after it: the words that came after."""
    parent: str = ""
    """The piece of context the piece belongs to."""
    pieces: str = ""
    """The pieces of the document, as the page shows them."""
    original: str = ""
    """The way to the file itself: the address the browser may open."""
    collection: str = ""
    language: str = "en"
    placeholders: dict[str, str] = field(default_factory=dict)
    """The words of the page, in the language of the page."""


def piece_meta(name: str, source: str, title: str) -> str:
    """The name of a piece, the document it is of, and the section it is in."""
    parts = []
    if name:
        parts.append(f'<span class="id">{escape(name)}</span>')
    if source:
        parts.append(f'<span class="addr">{document_link(source)}</span>')
    if title:
        parts.append(f'<span class="title">{escape(title)}</span>')
    return f'<div class="piece-meta">{" ".join(parts)}</div>'


def ways_out(original: str, source: str, name: str, said: dict[str, str]) -> str:
    """The ways out of the page: the file, the document, and the talk.

    The address of the file is made by the server: it carries the token of
    the page, and the page does not write tokens of its own.
    """
    links = []
    if original:
        links.append(f'<a href="{escape(original)}">{escape(said.get("the_original_file", "the original file"))}</a>')
    if source:
        links.append(
            f'<a href="/documents?document={escape(quote(str(source), safe=""))}'
            f'&piece={escape(quote(str(name), safe=""))}#piece-{escape(str(name))}">'
            f"{escape(said.get('the_document_page', 'the page of the document'))}</a>"
        )
    links.append(f'<a href="/">{escape(said.get("back_to_the_talk", "back to the talk"))}</a>')
    return f'<div class="way">{"".join(links)}</div>'


def missing_piece(name: str, said: dict[str, str], language: str = "en") -> str:
    """A piece that is not there: the page says so, and says where to go.

    A name that names nothing is a name the model made up, or a name of a
    piece that is not in this collection. The page says it in words and
    sends the reader back to the talk.
    """
    body = card(
        f"<h2>{escape(said.get('the_piece_is_not_there', 'there is no piece with this name'))}</h2>"
        f'<div class="empty">{escape(name)}</div>'
        f"{ways_out('', '', '', said)}"
    )
    return PIECE_HEAD.substitute(
        style=STYLE,
        lang=escape(language),
        collection="",
        back_to_the_talk=escape(said.get("back_to_the_talk", "back to the talk")),
        body=body,
    )


def missing_file(source: str, said: dict[str, str], language: str = "en") -> str:
    """A file that is not there: the page says so, and says where to go.

    The file of a document may be gone: the document was moved, or it was
    taken away. The piece of it is still in the index, and the page says so.
    """
    body = card(
        f"<h2>{escape(said.get('the_file_is_gone', 'the file is not there any more'))}</h2>"
        f'<div class="empty">{escape(source)}</div>'
        f"{ways_out('', '', '', said)}"
    )
    return PIECE_HEAD.substitute(
        style=STYLE,
        lang=escape(language),
        collection="",
        back_to_the_talk=escape(said.get("back_to_the_talk", "back to the talk")),
        body=body,
    )


def render_piece(view: PieceView) -> str:
    """The page of a piece: the words of it, and what is around it.

    The piece is in the index, so its words are always here: the file may
    be gone, the piece is not. The reader came to see where a claim came
    from, and the page says it in the words of the piece itself.
    """
    said = view.placeholders
    body = card(
        f"<h2>{escape(said.get('the_piece_of_the_citation', 'the piece behind the citation'))}</h2>"
        f"{piece_meta(view.name, view.source, view.title)}"
        f'<div class="raw">{escape(view.text)}</div>'
        f"{ways_out(view.original, view.source, view.name, said)}"
    )
    if view.before:
        body += card(
            f"<h2>{escape(said.get('the_piece_before', 'the piece before'))}</h2>"
            f'<div class="raw">{escape(view.before)}</div>'
        )
    if view.after:
        body += card(
            f"<h2>{escape(said.get('the_piece_after', 'the piece after'))}</h2>"
            f'<div class="raw">{escape(view.after)}</div>'
        )
    if view.parent:
        body += card(
            f"<h2>{escape(said.get('the_context_of_the_piece', 'the context of the piece'))}</h2>"
            f'<div class="raw">{escape(view.parent)}</div>'
        )
    if view.pieces:
        body += card(
            f"<h2>{escape(said.get('the_pieces_of_this_document', 'the pieces of this document'))}</h2>"
            f'<ul class="cut">{view.pieces}</ul>'
        )
    return PIECE_HEAD.substitute(
        style=STYLE,
        lang=escape(view.language),
        collection=view.collection,
        back_to_the_talk=escape(said.get("back_to_the_talk", "back to the talk")),
        body=body,
    )
