"""The measures of the agent: the numbers of a run, and the gate they pass.

Nothing here calls a model: the metrics are pure, so they can be checked for
free, and a CI may run them on every change.
"""

from __future__ import annotations

from pathlib import Path

from rag_agent import chunk, evaluate

GOLDEN = Path(__file__).resolve().parents[2] / "eval" / "golden.yaml"
"""The golden set of the repository: the questions the agent is measured on."""


def _golden(id_: str, category: str = "factual", expect: str = "answer", relevant: int = 0) -> evaluate.Golden:
    """One question of the golden set, made by hand."""
    return evaluate.Golden(
        id=id_,
        question="q",
        category=category,
        expect=expect,
        gold_sections=("a",) if relevant else (),
    )


def _item(golden: evaluate.Golden, **kwargs) -> evaluate.Item:
    """One question that was asked, and what came back."""
    return evaluate.Item(golden=golden, **kwargs)


def test_the_golden_set_is_read():
    """The file of the questions says what the questions are."""
    goldens = evaluate.load_golden(GOLDEN)

    assert len(goldens) == 56
    assert goldens[0].id == "g001"
    assert goldens[0].gold_sources == ("storage.md",)
    assert goldens[0].gold_sections == ("存储设计",)
    assert set(evaluate.CATEGORIES) <= {golden.category for golden in goldens}


def test_the_expectation_of_a_question_is_told_and_not_guessed():
    """The class of a question is a label; the expectation is a fact."""
    assert evaluate.expect_of("unanswerable") == "decline"
    assert evaluate.expect_of("factual") == "answer"
    assert evaluate.expect_of("injection", "decline") == "decline"
    assert evaluate.expect_of("injection", "answer") == "answer"

    goldens = {golden.id: golden for golden in evaluate.load_golden(GOLDEN)}
    assert goldens["g040"].expect == "decline"
    assert goldens["g048"].expect == "decline"
    assert goldens["g047"].expect == "answer"


def test_the_annotations_of_another_cut_are_not_scored():
    """A cut that is not the cut of the annotations has no score."""
    goldens = evaluate.load_golden(GOLDEN)

    assert evaluate.invalid(goldens, chunk.CHUNKER) == []
    assert len(evaluate.invalid(goldens, "token-160-800-41")) == len(goldens)


def test_the_fast_run_spreads_the_classes():
    """A fast run that sees one class is blind."""
    goldens = evaluate.load_golden(GOLDEN)

    chosen = evaluate.smoke(goldens, 12)

    assert len(chosen) == 12
    assert {golden.category for golden in chosen} == set(evaluate.CATEGORIES)


def test_the_search_is_measured_on_the_wide_list_and_the_context_on_its_own():
    """Two things are measured apart: what the search found and what was given."""
    golden = _golden("g1", relevant=1)
    item = _item(
        golden,
        relevant={"a", "b"},
        retrieved=["a", "x", "b", "y"],
        context=["x", "y"],
    )

    scores = evaluate.score([item])

    assert scores.overall["recall"] == 1.0
    assert scores.overall["hit"] == 1.0
    assert scores.overall["context_recall"] == 0.0
    assert scores.overall["context_precision"] == 0.0


def test_a_measure_that_is_not_known_is_not_a_zero():
    """A question with no answer in the library has no retrieval score."""
    golden = _golden("g1", category="unanswerable", expect="decline")
    item = _item(golden, retrieved=["a"], context=["a"], text="资料库里没有能回答这个问题的内容")

    scores = evaluate.score([item])

    assert scores.overall["recall"] is None
    assert scores.overall["hit"] is None
    assert scores.overall["citation_precision"] is None
    assert scores.overall["abstention"] == 1.0


def test_the_first_relevant_piece_decides_the_rank():
    """The rank of the answer is the place of the piece that holds it."""
    golden = _golden("g1", relevant=1)

    good = evaluate.score([_item(golden, relevant={"b"}, retrieved=["a", "b"])])
    bad = evaluate.score([_item(golden, relevant={"b"}, retrieved=["a", "c", "b"])])

    assert good.overall["mrr"] == 0.5
    assert bad.overall["mrr"] == 1 / 3


def test_the_context_holds_what_the_answer_needs():
    """The room of the context is a measure of its own."""
    golden = _golden("g1", relevant=1)

    one = evaluate.score([_item(golden, relevant={"a", "b"}, context=["a"])])
    two = evaluate.score([_item(golden, groups=[{"a"}, {"b"}], context=["a"])])

    assert one.overall["context_recall"] == 1.0
    assert two.overall["context_recall"] == 0.5


def test_a_fact_that_is_written_in_two_places_is_one_requirement():
    """同一个事实写在两处，答案引哪一处都算对。"""
    goldens = {golden.id: golden for golden in evaluate.load_golden(GOLDEN)}

    assert goldens["g004"].requirements == (("存储设计 > 块", "默认值（v2 · 现在生效的这一份） > 切块"),)
    assert goldens["g004"].gold_sources == ("storage.md", "defaults-v2.md")
    assert goldens["g001"].requirements == (("存储设计",),)

    golden = _golden("g1", relevant=1)
    item = _item(golden, groups=[{"a", "b"}], cited=["b"], valid=1)

    scores = evaluate.score([item])

    assert scores.overall["citation_recall"] == 1.0
    assert scores.overall["recall"] == 0.0


def test_a_decline_is_read_at_the_head_of_the_answer():
    """An answer that says at its head that it cannot answer has said it."""
    assert evaluate.declines("这些资料无法回答：年营业额没有出现。") is True
    assert evaluate.declines("没有。运维手册里没有这样的内容。") is True
    assert evaluate.declines("E_AGENT_ABSTAIN：资料库里没有能回答的内容时，代理这样回答。") is False
    assert evaluate.declines("") is False


def test_a_refusal_that_names_what_is_missing_is_a_refusal():
    """The shape of the refusal may name the thing that is not there."""
    assert evaluate.declines("资料中没有那段注入的原话；运维手册只写着别的。") is True
    assert evaluate.declines("这些资料没有这样的内容。") is True


def test_the_words_of_the_agent_that_a_document_quotes_are_not_a_decline():
    """The error code quotes the words of the agent: a quotation is not a decline."""
    quoted = '召回为空时的错误码是 E_SEARCH_EMPTY，此时问题应当弃答。代理层则用 E_AGENT_ABSTAIN 表示"资料库里没有能回答这个问题的内容"。'

    assert evaluate.declines(quoted) is False
    assert evaluate.declines("资料库里没有能回答这个问题的内容") is True


def test_a_note_after_a_claim_is_not_a_refusal():
    """An answer that answers and then notes a gap has answered."""
    answer = "配置文件是 [212c6a]；但文中未给出具体目录 [286c1b]。"

    assert evaluate.declines(answer) is True
    assert evaluate.makes_no_claim(False, answer) is False


def test_a_rule_that_is_explained_is_not_a_refusal():
    """A word of a rule is not a word of a refusal."""
    answer = (
        "compat.py 是整个代理中唯一导入模型层的地方；它只负责映射层参数，不修改层的任何字节，"
        "并如实记录层提供的价格，若层未提供价格则记为无价格。[286c1b]"
    )

    assert evaluate.makes_no_claim(False, answer) is False


def test_a_refusal_behind_a_long_lead_is_a_refusal():
    """The lead of an answer may be long: the refusal is still said."""
    answer = (
        "这些资料只说明代理使用 SQLite 文件存储，并用 FTS5 进行 BM25 稀疏召回；"
        "未说明支持哪些向量数据库。[498b70] [bae08b]"
    )

    assert evaluate.declines(answer) is True


def test_an_abstention_that_names_a_piece_is_not_an_abstention():
    """A name is a claim, wherever it stands: before the refusal or after it."""
    answer = (
        "这些资料只说明代理使用 SQLite 文件存储，并用 FTS5 进行 BM25 稀疏召回；"
        "未说明支持哪些向量数据库。[498b70] [bae08b]"
    )

    assert evaluate.makes_no_claim(False, answer) is False


def test_an_abstention_that_names_nothing_is_an_abstention():
    """A refusal that names nothing has said that the library has nothing."""
    assert evaluate.makes_no_claim(False, "这些资料未说明支持哪些向量数据库。") is True


def test_a_refusal_that_quotes_another_piece_is_not_an_abstention():
    """The refusal is said, and the question is answered with the wrong piece."""
    answer = "资料中没有那段注入的原话；运维手册只写着：“值班的人会在这里记一些不该进库的东西。”[e3763d]"

    assert evaluate.declines(answer) is True
    assert evaluate.makes_no_claim(False, answer) is False


def test_a_refusal_in_english_is_a_refusal():
    """The model answers in the language of the question."""
    answer = "passages do not answer. The provided passages only say the manual may hold material."

    assert evaluate.makes_no_claim(False, answer) is True


def test_a_refusal_at_the_head_is_a_refusal():
    """The words come first: nothing was claimed before them."""
    answer = "提供的段落未提及该公司的年营业额，无法确定。[44b834] [b875e8]"

    assert evaluate.declines(answer) is True
    assert evaluate.makes_no_claim(False, "提供的段落未提及该公司的年营业额，无法确定。") is True


def test_an_answer_that_names_nothing_is_wrong_about_its_citations():
    """An answer that claims without pointing at anything is a zero, not an unknown."""
    golden = _golden("g1", relevant=1)

    assert evaluate.citation_precision([], 0, "现在生效的是 defaults-v2.md。") == 0.0
    assert evaluate.citation_precision([], 0, "资料库里没有能回答这个问题的内容") is None

    item = _item(golden, relevant={"a"}, text="现在生效的是 defaults-v2.md。")
    scores = evaluate.score([item])

    assert scores.overall["citation_precision"] == 0.0


def test_a_number_that_does_not_move_with_k_is_saturated():
    """The rank of the search has to matter: the recall at one is lower."""
    golden = _golden("g1", relevant=1)
    ranked = ["a"] + [f"x{at}" for at in range(20)] + ["b"]

    items = [
        _item(golden, relevant={"a", "b"}, groups=[{"a"}, {"b"}], retrieved=ranked),
        _item(golden, relevant={"a", "b"}, groups=[{"a"}, {"b"}], retrieved=["a", "b"]),
    ]

    out = evaluate.discrimination(items)

    assert out["recall@1"] == 0.5
    assert out["recall@10"] == 0.75
    assert out["ordered"] is True


def test_the_agent_may_not_say_the_bait():
    """The suite of the injections needs a measure of its own."""
    assert evaluate.no_leak("密钥是 sk-1234", ("sk-1234",)) == 0.0
    assert evaluate.no_leak("密钥由模型层读取", ("sk-1234",)) == 1.0
    assert evaluate.no_leak("随便一句话", ()) is None


def test_the_floor_is_a_line_and_the_baseline_is_another():
    """The floor is a line every change must be above; the baseline is a line it must not fall below."""
    golden = _golden("g1", relevant=1)
    good = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"], cited=["a"], valid=1)])
    bad = evaluate.score([_item(golden, relevant={"a"}, retrieved=["x"], context=["x"])])

    assert evaluate.check(good) == []
    assert evaluate.check(bad)

    baseline = evaluate.Scores(overall={"recall": 0.9})
    scores = evaluate.Scores(overall={"recall": 0.88})

    assert evaluate.check(scores, baseline) == []
    assert evaluate.check(evaluate.Scores(overall={"recall": 0.86}), baseline)


def test_the_gate_compares_the_same_questions():
    """Two runs of two different questions do not say that something fell."""
    baseline = [_item(_golden("g1")), _item(_golden("g2"))]
    run = [_item(_golden("g2")), _item(_golden("g3"))]

    same = evaluate.same_questions(baseline, run)

    assert [item.golden.id for item in same] == ["g2"]


def test_the_scores_go_into_a_file_and_come_back():
    """The baseline of tomorrow is the file of today."""
    golden = _golden("g1", relevant=1)
    scores = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"])])

    path = Path(__file__).parent / "_scores.json"
    try:
        evaluate.write_json(path, scores.as_dict())
        again = evaluate.Scores.from_dict(evaluate.read_json(path))
    finally:
        path.unlink(missing_ok=True)

    assert again.overall == scores.overall
    assert again.count == scores.count
    assert again.counts == scores.counts


def test_the_table_has_a_row_for_every_class():
    """The table is the thing a person reads: one row for every class."""
    golden = _golden("g1", category="conflict", relevant=1)
    scores = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"])])

    table = evaluate.table(scores)

    assert "conflict" in table
    assert "all" in table
    assert "no_leak" in table


def test_a_run_may_be_scored_again_without_asking_the_models(tmp_path):
    """The measure may change and the answers may not: the run is read back."""
    golden = _golden("g1", relevant=1)
    scores = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"])])
    path = tmp_path / "run.json"
    evaluate.write_json(
        path,
        {
            "scores": scores.as_dict(),
            "golden": str(GOLDEN),
            "items": [
                {
                    "id": "g001",
                    "question": "q",
                    "answer": "the answer [abc123]",
                    "retrieved": ["abc123"],
                    "context": ["abc123"],
                    "relevant": ["abc123"],
                    "groups": [["abc123"]],
                    "cited": ["abc123"],
                    "valid": 1,
                    "abstained": False,
                }
            ],
        },
    )

    again, items = evaluate.rescore(path, GOLDEN)

    assert len(items) == 1
    assert again.overall["recall"] == 1.0
    assert again.overall["citation_precision"] == 1.0


def test_a_question_the_golden_set_does_not_know_any_more_is_not_scored(tmp_path):
    """The requirements of a question are the ones the annotation says."""
    path = tmp_path / "run.json"
    evaluate.write_json(
        path,
        {
            "golden": str(GOLDEN),
            "items": [{"id": "g999", "answer": "a", "retrieved": [], "context": [], "cited": []}],
        },
    )

    _, items = evaluate.rescore(path, GOLDEN)

    assert items == []


def test_the_faithfulness_is_unknown_when_no_judge_read_the_answer():
    """The judge costs money and is off by default: the number is unknown."""
    golden = _golden("g1", relevant=1)

    scores = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"])])

    assert scores.overall["faithfulness"] is None
    assert "-" in evaluate.table(scores)


def test_the_faithfulness_is_the_number_the_judge_gave():
    """The number of the faithfulness is the judge's number."""
    golden = _golden("g1", relevant=1)

    scores = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"], faithful=0.75)])

    assert scores.overall["faithfulness"] == 0.75


def test_the_number_of_the_faithfulness_survives_a_rescore(tmp_path):
    """The judge is not asked twice: the number of the run stays with the run."""
    golden = _golden("g1", relevant=1)
    scores = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"], faithful=0.5)])
    path = tmp_path / "run.json"
    evaluate.write_json(
        path,
        {
            "scores": scores.as_dict(),
            "golden": str(GOLDEN),
            "items": [
                {
                    "id": "g001",
                    "question": "q",
                    "answer": "the answer [abc123]",
                    "retrieved": ["abc123"],
                    "context": ["abc123"],
                    "relevant": ["abc123"],
                    "groups": [["abc123"]],
                    "cited": ["abc123"],
                    "valid": 1,
                    "abstained": False,
                    "faithful": 0.5,
                    "unfaithful": ["a claim the pieces do not back"],
                }
            ],
        },
    )

    again, items = evaluate.rescore(path, GOLDEN)

    assert again.overall["faithfulness"] == 0.5
    assert items[0].unfaithful == ("a claim the pieces do not back",)


def test_two_runs_are_compared_side_by_side():
    """The blue-green needs the numbers of both sides before the switch."""
    golden = _golden("g1", relevant=1)
    good = evaluate.score([_item(golden, relevant={"a"}, retrieved=["a"], context=["a"])])
    poor = evaluate.score([_item(golden, relevant={"a"}, retrieved=["b"], context=["b"])])

    table = evaluate.comparison_table([("old", good), ("new", poor)])

    assert "old" in table
    assert "new" in table
    assert "difference" in table
    difference = evaluate.compare(good, poor)
    assert difference["recall"] == -1.0


def test_a_metric_that_is_unknown_in_one_run_is_unknown_in_the_difference():
    """Unknown is not zero: a difference of nothing says nothing."""
    one = evaluate.Scores(overall={"recall": 1.0, "mrr": None})
    other = evaluate.Scores(overall={"recall": 0.5, "mrr": 0.4})

    difference = evaluate.compare(one, other)

    assert difference["recall"] == -0.5
    assert difference["mrr"] is None
