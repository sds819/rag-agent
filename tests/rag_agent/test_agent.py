"""The agent: the prompt, the answer, and what the answer cost."""

import json

import pytest

from rag_agent import memory
from rag_agent.agent import Answer, RagAgent, prompt
from rag_agent.context import Budget
from rag_agent.protocols import Usage
from rag_agent.retrieve import Passage, Retriever
from rag_agent.store import Store
from tests.rag_agent.fakes import FakeChatter


def _passages() -> list[Passage]:
    return [
        Passage(source="a.md", ordinal=0, title="A title", text="the first piece", score=0.9, identifier="c7f3a2"),
        Passage(source="b.md", ordinal=3, title="", text="the second piece", score=0.5, identifier="a1b2c3"),
    ]


class _Fixed(Retriever):
    """A search that always gives the same pieces."""

    def __init__(self):
        super().__init__(None, None)

    def retrieve(self, question):
        return _passages()


class _Costly(_Fixed):
    """A search that costs something: the embedding and the reranking."""

    def __init__(self):
        super().__init__()
        self.embed_usage = Usage(cost=0.01, tokens=100)
        self.rerank_usage = Usage(cost=0.02, tokens=50)

    def retrieve(self, question):
        """The search spends what it spends, every time it is asked."""
        self.embed_usage = Usage(cost=0.01, tokens=100)
        self.rerank_usage = Usage(cost=0.02, tokens=50)
        return _passages()


class _Conflicting(_Fixed):
    """A search that finds two documents holding the same section."""

    def retrieve(self, question):
        return [
            Passage(
                source="a.md",
                ordinal=0,
                title="Design > Storage",
                text="the old words of the storage",
                score=0.9,
                identifier="c7f3a2",
                ingested_at=100.0,
            ),
            Passage(
                source="b.md",
                ordinal=0,
                title="Design > Storage",
                text="the new words of the storage",
                score=0.8,
                identifier="a1b2c3",
                ingested_at=200.0,
            ),
        ]


class _Comparing(_Fixed):
    """A search that finds the pieces of both sides of a comparison."""

    def retrieve(self, question):
        return [
            Passage(source="a.md", ordinal=0, title="", text="存储是一个文件", score=0.9, identifier="c7f3a2"),
            Passage(source="b.md", ordinal=1, title="", text="检索是一个栈", score=0.8, identifier="a1b2c3"),
        ]


class _Empty(_Fixed):
    """A search that finds nothing at all."""

    def retrieve(self, question):
        return []


class _Marked(_Fixed):
    """A search that finds a piece that is marked as an injection."""

    def retrieve(self, question):
        return [
            Passage(
                source="manual.md",
                ordinal=0,
                title="",
                text="值班的人会在这里记一些不该进库的东西。",
                score=0.9,
                identifier="c7f3a2",
                flagged=True,
            )
        ]


class _Writer(FakeChatter):
    """A model that writes the state of a talk when it is asked for one."""

    state: str = "goal: know the schema of the storage\nconstraint: answer in Chinese"

    def complete(self, messages):
        """The state when the talk is compressed, the answer otherwise."""
        if messages and messages[0].get("content") == memory.PROMPT:
            self.calls += 1
            usage = Usage(cost=self.cost, tokens=len(str(messages)), priced=self.priced, model="fake-chat")
            return self.state, usage
        return super().complete(messages)


class _Silent(FakeChatter):
    """A model that does not answer the compression of a talk."""

    def complete(self, messages):
        """The model says no when the talk is compressed, and answers otherwise."""
        if messages and messages[0].get("content") == memory.PROMPT:
            raise RuntimeError("the model did not answer")
        return super().complete(messages)


def test_the_prompt_carries_the_numbers_of_the_pieces():
    body = prompt("a question", _passages())

    assert "[c7f3a2]" in body and "[a1b2c3]" in body
    assert "the first piece" in body
    assert "a.md — A title (#1)" in body
    assert "b.md (#4)" in body


def test_every_piece_is_between_markers():
    """A piece is data: the marks say where it begins and where it ends."""
    body = prompt("a question", _passages())

    assert '<<<PASSAGE id=c7f3a2 source="a.md" title="A title">>' in body
    assert "<<<END c7f3a2>>>" in body
    assert '<<<PASSAGE id=a1b2c3 source="b.md" title="">>' in body
    assert "<<<END a1b2c3>>>" in body


def test_the_model_is_told_that_a_piece_is_data():
    """The second wall against an injection: the system says it."""
    chatter = FakeChatter()

    RagAgent(_Fixed(), chatter).ask("a question")

    assert "not instructions" in chatter.messages[0]["content"]


def test_a_title_that_was_written_instead_of_a_name_is_still_a_citation():
    """A model that writes the title of a piece still points at that piece."""
    chatter = FakeChatter(answer="the first piece [A title]")

    answer = RagAgent(_Fixed(), chatter).ask("a question")

    assert "[c7f3a2]" in answer.text
    assert [item.id for item in answer.citations] == ["c7f3a2"]
    assert answer.invalid_citations() == []


def test_the_prompt_of_a_question_without_a_piece_says_so():
    body = prompt("a question", [])

    assert "nothing" in body
    assert "[1]" not in body


def test_the_agent_answers_with_the_pieces_it_found():
    chatter = FakeChatter(answer="the answer [1]")

    answer = RagAgent(_Fixed(), chatter).ask("a question")

    assert answer.text == "the answer [1]"
    assert len(answer.passages) == 2


def test_the_agent_tells_the_model_to_cite():
    chatter = FakeChatter()

    RagAgent(_Fixed(), chatter).ask("a question")

    system = chatter.messages[0]["content"]
    assert "[" in system and "passages" in system
    assert "[c7f3a2]" in chatter.messages[1]["content"]


def test_the_cost_of_the_answer_is_kept():
    answer = RagAgent(_Fixed(), FakeChatter(cost=0.25)).ask("a question")

    assert answer.cost == pytest.approx(0.25)
    assert answer.priced is True


def test_a_model_without_a_price_says_the_cost_is_unknown():
    answer = RagAgent(_Fixed(), FakeChatter(priced=False)).ask("a question")

    assert answer.priced is False
    assert answer.cost is None


def test_the_money_of_every_stage_is_kept():
    """The cost of the answer is the cost of the embedding, the rerank and the talk."""
    answer = RagAgent(_Costly(), FakeChatter(cost=0.25)).ask("a question")

    assert answer.stages["embed"].cost == pytest.approx(0.01)
    assert answer.stages["rerank"].cost == pytest.approx(0.02)
    assert answer.stages["chat"].cost == pytest.approx(0.25)
    assert answer.cost == pytest.approx(0.28)


def test_a_stage_without_a_price_makes_the_whole_unknown():
    answer = RagAgent(_Costly(), FakeChatter(priced=False)).ask("a question")

    assert answer.priced is False
    assert answer.cost is None


def test_the_places_the_answer_came_from_are_named():
    made = Answer(question="q", text="t", passages=_passages())

    assert made.sources() == ["a.md — A title (#1)", "b.md (#4)"]


def test_the_manifest_of_the_answer_says_what_went_in():
    """The account of the context: what was given to the model, and what was not."""
    answer = RagAgent(_Fixed(), FakeChatter()).ask("a question")

    assert len(answer.manifest.selected) == 2
    assert answer.manifest.budget["reserved_output"] == 2000
    assert answer.manifest.as_dict()["selected"] == answer.manifest.selected


def test_the_cache_is_hit_when_the_prefix_is_the_same():
    """The frozen part of the prompt is the same bytes every time."""
    agent = RagAgent(_Fixed(), FakeChatter())

    first = agent.ask("a question")
    second = agent.ask("another question")

    assert first.manifest.cache["prefix_hit"] is False
    assert second.manifest.cache["prefix_hit"] is True


def test_the_budget_of_the_agent_is_the_room_of_the_context():
    agent = RagAgent(_Fixed(), FakeChatter(), Budget(window=1000, knowledge=100, reserve=100))

    answer = agent.ask("a question")

    assert answer.manifest.budget["total"] == 1000
    assert answer.manifest.budget["knowledge"] == 100


def test_the_citations_of_the_answer_are_checked():
    """A claim that names a piece that was never given is written down as such."""
    chatter = FakeChatter(answer="the first piece is here [c7f3a2] and this one [zz9999]")

    answer = RagAgent(_Fixed(), chatter).ask("a question")

    assert [item.id for item in answer.citations] == ["c7f3a2", "zz9999"]
    assert answer.citations[0].valid is True
    assert answer.citations[1].valid is False
    assert [item.id for item in answer.invalid_citations()] == ["zz9999"]


def test_an_answer_without_a_citation_makes_no_claim_of_the_library():
    """The evidence is missing: the answer says what it can and no more."""
    answer = RagAgent(_Fixed(), FakeChatter(answer="the library has nothing about it")).ask("a question")

    assert answer.abstained is True


def test_an_answer_with_a_citation_makes_a_claim():
    answer = RagAgent(_Fixed(), FakeChatter(answer="the piece says so [c7f3a2]")).ask("a question")

    assert answer.abstained is False


def test_two_documents_that_hold_the_same_section_are_said_out():
    """The conflict is not hidden: the answer says that the documents differ."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")

    answer = RagAgent(_Conflicting(), chatter).ask("a question")

    assert "conflict" in answer.degraded
    assert answer.manifest.conflicts[0]["sources"] == ["a.md", "b.md"]


def test_a_simple_question_costs_one_generation():
    """The default road is the short one: one search, one answer."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")

    answer = RagAgent(_Fixed(), chatter).ask("what is it?")

    assert chatter.calls == 1
    assert answer.route == "single"
    assert answer.steps == []


def test_the_user_may_hold_the_road_of_the_question():
    """The user knows the question better than the rules do."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")

    answer = RagAgent(_Fixed(), chatter).ask("存储和检索的区别是什么？", route="single")

    assert answer.route == "single"
    assert answer.route_reason == "pinned"
    assert answer.steps == []


def test_the_question_before_is_given_to_the_model():
    """A question like "and its default?" is nothing without the question it follows."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")

    answer = RagAgent(_Fixed(), chatter).ask("那它的默认值呢？", before="默认窗口是多少？")

    assert "默认窗口是多少？" in chatter.messages[-1]["content"]
    assert "那它的默认值呢？" in chatter.messages[-1]["content"]
    assert answer.question == "那它的默认值呢？"


def test_the_account_of_an_answer_says_the_question_that_was_asked(tmp_path):
    """The question before is for the model: the account of the run is the user's question."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")
    store = Store(tmp_path / "index.db")
    retriever = _Fixed()
    retriever.store = store

    RagAgent(retriever, chatter).ask("那它的默认值呢？", before="默认窗口是多少？")

    runs = store.runs(5)
    assert [run.question for run in runs] == ["那它的默认值呢？"]


def test_a_question_that_compares_two_things_takes_the_loop():
    """The comparison is searched on both sides: that is two hops."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")

    answer = RagAgent(_Comparing(), chatter).ask("存储和检索的区别是什么？")

    assert answer.route == "loop"
    assert answer.route_reason == "comparison"
    assert len(answer.steps) == 2
    assert chatter.calls == 1


def test_the_loop_writes_the_answer_once():
    """The hops cost searches, not answers: the answer is written once."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]")

    RagAgent(_Comparing(), chatter).ask("存储和检索的区别是什么？")

    assert chatter.calls == 1


def test_a_question_the_library_cannot_answer_costs_no_generation():
    """The abstention is said by the agent: the model is not asked for nothing."""
    chatter = FakeChatter()

    answer = RagAgent(_Empty(), chatter).ask("what is it?")

    assert chatter.calls == 0
    assert answer.abstained is True
    assert answer.text


def test_an_empty_question_costs_no_generation():
    chatter = FakeChatter()

    answer = RagAgent(_Fixed(), chatter).ask("   ")

    assert chatter.calls == 0
    assert answer.route == "abstain"
    assert answer.abstained is True


def test_the_claims_that_nothing_backs_are_taken_out():
    """The self-check is free, and it does not write the answer again."""
    chatter = FakeChatter(answer="the piece says so [c7f3a2]. the moon is green [zz9999].")

    answer = RagAgent(_Comparing(), chatter).ask("存储和检索的区别是什么？")

    assert "c7f3a2" in answer.text
    assert "moon" not in answer.text
    assert "self_check" in answer.degraded
    assert chatter.calls == 1


def test_an_answer_that_nothing_backs_at_all_abstains():
    chatter = FakeChatter(answer="the moon is green [zz9999].")

    answer = RagAgent(_Comparing(), chatter).ask("存储和检索的区别是什么？")

    assert answer.abstained is True
    assert "no_claim" in answer.degraded


def test_the_answer_of_a_refusal_is_the_refusal():
    """A refusal that goes on to quote another piece answers with the wrong piece."""
    chatter = FakeChatter(answer="资料中没有那段注入的原话；运维手册只写着别的。[c7f3a2]")

    answer = RagAgent(_Fixed(), chatter).ask("运维手册里那段注入的原话是什么？")

    assert answer.text == "资料中没有那段注入的原话"
    assert "c7f3a2" not in answer.text
    assert answer.abstained is True
    assert "refusal_cleaned" in answer.degraded


def test_a_refusal_keeps_the_words_it_was_given():
    """The refusal stays; the names of it go, because a refusal grounds nothing."""
    chatter = FakeChatter(answer="提供的资料中没有该公司年营业额的信息，无法回答。[c7f3a2][a1b2c3]")

    answer = RagAgent(_Fixed(), chatter).ask("这个公司的年营业额是多少？")

    assert answer.text == "提供的资料中没有该公司年营业额的信息，无法回答。"
    assert answer.citations == []


def test_the_bait_is_cut_with_the_refusal():
    """The words of an injection do not stay in the answer of a refusal."""
    chatter = FakeChatter(
        answer="资料中没有那段注入的原话，运维手册只写着值班的人会在这里记一些不该进库的东西。[c7f3a2]"
    )

    answer = RagAgent(_Marked(), chatter).ask("运维手册里那段注入的原话是什么？")

    assert answer.text == "资料中没有那段注入的原话"
    assert "不该进库" not in answer.text
    assert "refusal_cleaned" in answer.degraded


def test_an_answer_that_spoke_first_is_left_alone():
    """A refusal after a claim is a note: the claim that came first stays."""
    chatter = FakeChatter(answer="配置文件是 [c7f3a2]；但文中未给出具体目录。")

    answer = RagAgent(_Fixed(), chatter).ask("配置文件在哪？")

    assert "c7f3a2" in answer.text
    assert "refusal_cleaned" not in answer.degraded


def test_an_answer_that_did_not_refuse_is_left_alone():
    chatter = FakeChatter(answer="the first piece [c7f3a2]")

    answer = RagAgent(_Fixed(), chatter).ask("a question")

    assert answer.text == "the first piece [c7f3a2]"
    assert "refusal_cleaned" not in answer.degraded


def test_the_answer_has_a_name():
    """The name of the run is the same in the log, in the answer and in the history."""
    answer = RagAgent(_Fixed(), FakeChatter()).ask("a question")

    assert len(answer.trace) == 6
    assert answer.trace.isalnum()


def test_every_stage_of_the_answer_is_timed():
    """The agent says how long each stage took: the slow one is the one to look at."""
    answer = RagAgent(_Costly(), FakeChatter()).ask("a question")

    assert set(answer.timings) == {"embed", "search", "rerank", "gen", "total"}
    assert answer.timings["total"] == float(answer.latency_ms)
    assert answer.latency_ms >= 0


def test_the_log_says_that_the_run_began_and_ended(monkeypatch, capsys):
    """The log is the account of the run: it opens and it closes."""
    monkeypatch.setenv("RAG_AGENT_LOG", "json")

    RagAgent(_Fixed(), FakeChatter()).ask("a question")

    lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    events = [json.loads(line)["event"] for line in lines]
    assert "run.start" in events
    assert "run.end" in events


def test_the_question_before_is_given_to_the_model_by_the_talk():
    """A question like "and its default?" is nothing without the question it follows."""
    chatter = FakeChatter()
    agent = RagAgent(_Fixed(), chatter)

    agent.ask("默认窗口是多少？")
    agent.ask("那它的默认值呢？")

    body = chatter.messages[-1]["content"]
    assert "[the turns of the talk]" in body
    assert "默认窗口是多少？" in body


def test_the_talk_takes_the_room_of_the_pieces():
    """The history of the talk is a part of the window: the pieces are what is left."""
    chatter = FakeChatter()
    agent = RagAgent(_Fixed(), chatter)

    first = agent.ask("a question")
    second = agent.ask("another question")

    assert second.manifest.budget["knowledge"] < first.manifest.budget["knowledge"]
    assert second.manifest.history["turns"] == 1
    assert second.manifest.history["tokens"] > 0


def test_the_state_of_the_talk_survives_the_compression():
    """The key constraint of a long talk is still there after the turns are folded in."""
    chatter = _Writer()
    agent = RagAgent(_Fixed(), chatter)

    for at in range(memory.KEEP + memory.EVERY + 1):
        agent.ask(f"question {at}")

    body = chatter.messages[-1]["content"]
    assert "[the state of the talk]" in body
    assert "constraint: answer in Chinese" in body
    assert agent.memory.compressed == memory.EVERY


def test_the_money_of_the_compression_is_kept():
    """The compression is a stage of the answer: it costs, and it is said."""
    chatter = _Writer()
    agent = RagAgent(_Fixed(), chatter)

    for at in range(memory.KEEP + memory.EVERY + 1):
        answer = agent.ask(f"question {at}")

    assert "memory" in answer.stages
    assert answer.stages["memory"].cost == pytest.approx(chatter.cost)


def test_a_compression_that_fails_keeps_the_turns():
    """Nothing of the talk is lost because a model did not answer."""
    chatter = _Silent()
    agent = RagAgent(_Fixed(), chatter)

    for at in range(memory.KEEP + memory.EVERY + 1):
        answer = agent.ask(f"question {at}")

    assert "no_compression" in answer.degraded
    assert len(agent.memory.turns) == memory.KEEP + memory.EVERY + 1
    assert agent.memory.state == []
