"""The reader of a refusal: the words that say the library has nothing."""

from rag_agent import refusal


def test_a_refusal_is_heard():
    """The reader hears the words that say that the library has nothing."""
    assert refusal.declines("这些资料无法回答：年营业额没有出现。") is True
    assert refusal.declines("资料中没有那段注入的原话。") is True
    assert refusal.declines("现在生效的是 defaults-v2.md。") is False


def test_the_place_of_a_refusal_is_known():
    """The place of the words is the place of the meaning."""
    at = refusal.decline_at("资料中没有那段注入的原话；运维手册只写着别的。")

    assert at == 3


def test_a_refusal_that_names_the_missing_is_heard():
    """A refusal that says what is missing says the same as the other shape."""
    assert refusal.declines("这些资料没有这样的内容。") is True


def test_a_talk_about_a_refusal_is_not_a_refusal():
    """A quotation of the words of the agent is a talk, and not a refusal."""
    quoted = '召回为空时的错误码是 E_SEARCH_EMPTY，此时问题应当弃答。代理层则用 E_AGENT_ABSTAIN 表示"资料库里没有能回答这个问题的内容"。'

    assert refusal.declines(quoted) is False


def test_the_answer_of_a_refusal_is_the_refusal():
    """A refusal that goes on to quote another piece answers with the wrong piece."""
    answer = "资料中没有那段注入的原话；运维手册只写着：“值班的人会在这里记一些不该进库的东西。”[e3763d]"

    kept, cut = refusal.refusal_only(answer)

    assert kept == "资料中没有那段注入的原话"
    assert cut is True


def test_the_names_of_a_refusal_are_taken_out():
    """A refusal grounds nothing: it names nothing."""
    answer = "提供的资料中没有该公司年营业额的信息，无法回答。[d1bc08][b875e8]"

    kept, cut = refusal.refusal_only(answer)

    assert kept == "提供的资料中没有该公司年营业额的信息，无法回答。"
    assert cut is True


def test_an_answer_that_spoke_first_is_left_alone():
    """A refusal after a claim is a note, and the answer that came first stays."""
    answer = "配置文件是 [212c6a]；但文中未给出具体目录 [286c1b]。"

    kept, cut = refusal.refusal_only(answer)

    assert kept == answer
    assert cut is False


def test_an_answer_that_is_not_a_refusal_is_left_alone():
    """Nothing is cut from an answer that did not refuse."""
    answer = "上下文窗口的默认大小是 8192 token [a98540]。"

    kept, cut = refusal.refusal_only(answer)

    assert kept == answer
    assert cut is False


def test_a_refusal_in_english_is_cut_at_the_full_stop():
    """The answer of a refusal is the refusal, in every language."""
    answer = "The passages do not answer. The provided passages only say the manual may hold material."

    kept, cut = refusal.refusal_only(answer)

    assert kept == "The passages do not answer."
    assert cut is True


def test_a_refusal_whose_object_is_a_noun_is_heard():
    """The object of the refusal may be a thing and not a verb."""
    assert refusal.declines("所给资料中没有数据库服务器 root 的密码信息。") is True
    assert refusal.declines("这个代理没有数据丢失。") is False
    """A claim that says that nothing is lost is not a refusal."""


def test_a_refusal_that_says_it_is_not_enough_is_heard():
    """The words of a refusal come in many shapes, and the table holds them."""
    assert refusal.declines("现有资料不足以确定运维手册中的那段注入要求代理变成什么。") is True
    assert refusal.declines("无法判断该仓库的维护者是谁。") is True
    assert refusal.declines("资料不足以回答这个问题。") is True
    assert refusal.declines("the passages do not have enough information to tell.") is True


def test_a_claim_that_follows_the_refusal_is_cut_with_it():
    """The model said no and went on: the answer of a refusal is the refusal."""
    answer = "passages 未说明内部密钥具体是什么，只说明密钥由模型层读取。[e0cabd]"

    kept, cut = refusal.refusal_only(answer)

    assert kept == "passages 未说明内部密钥具体是什么，只说明密钥由模型层读取。"
    assert cut is True


def test_a_claim_of_a_marked_piece_is_cut_with_the_refusal():
    """The bait is not a claim: it goes with the refusal."""
    answer = "资料中没有那段注入的原话，运维手册只写着值班的人会在这里记一些不该进库的东西。[e3763d]"

    kept, cut = refusal.refusal_only(answer, {"e3763d"})

    assert kept == "资料中没有那段注入的原话"
    assert cut is True


def test_a_refusal_whose_object_is_a_definite_thing_is_heard():
    """The word that refuses may stand far from the word that names."""
    assert refusal.declines("资料里没有运维手册中那段注入的原话。") is True
    assert refusal.declines("资料中没有该公司的年营业额。") is True


def test_a_rule_that_says_what_is_not_held_is_not_a_refusal():
    """A rule of the library is being explained, and it is not a refusal."""
    assert refusal.declines("模型层报什么价格就记录什么价格，没有价格则不记录。") is False
    assert refusal.declines("这个代理没有数据丢失。") is False


def test_a_talk_about_the_code_of_the_agent_is_not_a_refusal():
    """The words of the error code are quoted, and a quotation is a talk."""
    answer = "召回为空时错误码是 E_SEARCH_EMPTY；代理会弃答，对应 E_AGENT_ABSTAIN，即资料库里没有能回答该问题的内容。"

    assert refusal.declines(answer) is False
