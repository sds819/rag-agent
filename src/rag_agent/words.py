"""The words of the command: English and Chinese.

Every word of the command exists in both languages, and the test asks for it.
"""

from __future__ import annotations

import os

WORDS: dict[str, dict[str, str]] = {
    "lang_option": {
        "en": "the language of the words of the command: en or zh",
        "zh": "命令输出的语言：en 或 zh",
    },
    "indexed": {
        "en": "indexed {pieces} pieces of {documents} documents",
        "zh": "已索引 {documents} 篇文档，共 {pieces} 块",
    },
    "index_empty": {
        "en": "the index is empty: read a document first",
        "zh": "索引是空的：先用 ingest 读入文档",
    },
    "answer_of": {
        "en": "the answer",
        "zh": "回答",
    },
    "pieces_of": {
        "en": "the pieces the answer was made of",
        "zh": "回答所依据的资料",
    },
    "no_pieces": {
        "en": "no piece of the library answers the question",
        "zh": "资料库里没有能回答这个问题的内容",
    },
    "cost": {
        "en": "cost",
        "zh": "花费",
    },
    "cost_unknown": {
        "en": "cost unknown: the model has no price",
        "zh": "花费未知：该模型没有价格",
    },
    "tokens": {
        "en": "tokens",
        "zh": "tokens",
    },
    "roles_of": {
        "en": "the models of the agent",
        "zh": "代理用的模型",
    },
    "role": {
        "en": "role",
        "zh": "角色",
    },
    "model": {
        "en": "model",
        "zh": "模型",
    },
    "source": {
        "en": "source",
        "zh": "来源",
    },
    "none": {
        "en": "none: the agent works without it",
        "zh": "没有：代理没有它也能工作",
    },
    "no_model": {
        "en": "the registry has no model of the role '{role}'",
        "zh": "注册表里没有角色 '{role}' 的模型",
    },
    "no_rerank": {
        "en": "the pieces are ordered by the fusion alone: the registry has no rerank model",
        "zh": "块只按融合排序：注册表里没有重排模型",
    },
    "no_words": {
        "en": "the words of the question were in no piece: only the vector spoke",
        "zh": "问题里的字词没有出现在任何块里：只有向量说话",
    },
    "model_timeout": {
        "en": "the model did not answer in time",
        "zh": "模型没有在时限内回答",
    },
    "degraded": {
        "en": "the answer is degraded: {what}",
        "zh": "回答已降级：{what}",
    },
    "documents": {
        "en": "the documents of the index",
        "zh": "索引里的文档",
    },
    "pieces": {
        "en": "pieces",
        "zh": "块数",
    },
    "nothing_indexed": {
        "en": "nothing is indexed yet",
        "zh": "还没有索引任何文档",
    },
    "the_page_is_at": {
        "en": "the page is at",
        "zh": "页面在",
    },
    "question": {
        "en": "question",
        "zh": "问题",
    },
    "ask": {
        "en": "ask",
        "zh": "提问",
    },
    "ingest": {
        "en": "ingest: read documents into the index",
        "zh": "ingest：把文档读进索引",
    },
    "models": {
        "en": "models: the models of the roles",
        "zh": "models：各角色的模型",
    },
    "web": {
        "en": "web: the page that asks",
        "zh": "web：提问的页面",
    },
    "collection": {
        "en": "the collection of the index",
        "zh": "索引里的集合",
    },
    "embedded": {
        "en": "embedded {embedded} pieces, {reused} taken from the cache, {skipped} left alone",
        "zh": "新嵌入 {embedded} 块，{reused} 块来自缓存，{skipped} 篇没有变化",
    },
    "migrate": {
        "en": "migrate: bring an index of the old shape into a new one",
        "zh": "migrate：把旧形状的索引搬进新的索引",
    },
    "migrated": {
        "en": "migrated {pieces} pieces, with their vectors",
        "zh": "已迁移 {pieces} 块，向量一并带过",
    },
    "reason_low_score": {
        "en": "the score of the piece is under the floor",
        "zh": "这块的分数低于门槛",
    },
    "reason_duplicate": {
        "en": "another piece already says the same thing",
        "zh": "已经有块说了同样的话",
    },
    "reason_budget": {
        "en": "the piece does not fit the room of the context",
        "zh": "这块放不进上下文的房间",
    },
    "reason_filtered": {
        "en": "the document of the piece is not wanted",
        "zh": "这块所属的文档不在要找的范围里",
    },
    "conflict": {
        "en": "two documents hold the same section: the newest one is written first",
        "zh": "两份文档写着同一节：更新的那份排在前面",
    },
    "citation_invalid": {
        "en": "the claim names a piece that is not in the library: {id}",
        "zh": "这条结论指向的资料不在库里：{id}",
    },
    "abstained": {
        "en": "the answer makes no claim of the documents",
        "zh": "回答没有从资料里得出任何结论",
    },
    "flagged": {
        "en": "{count} pieces tried to speak for themselves, and were marked",
        "zh": "有 {count} 块资料试图发号施令，已被标记",
    },
    "no_evidence": {
        "en": "the loop took the tools and nothing answered the question",
        "zh": "代理环用过了工具，没有资料能回答这个问题",
    },
    "no_claim": {
        "en": "no claim of the answer is backed by the library",
        "zh": "回答里没有一句话有资料支撑",
    },
    "self_check": {
        "en": "the claims that nothing backs were taken out of the answer",
        "zh": "没有资料支撑的结论已从回答中去掉",
    },
    "route": {
        "en": "route",
        "zh": "路线",
    },
    "empty_question": {
        "en": "the question is empty",
        "zh": "问题是空的",
    },
    "runs": {
        "en": "runs: the history of the answers",
        "zh": "runs：回答的历史",
    },
    "run_history": {
        "en": "the answers of the agent, the newest first",
        "zh": "代理的回答，最新的在前",
    },
    "invalid": {
        "en": "invalid citations",
        "zh": "无效引用",
    },
    "latency": {
        "en": "latency",
        "zh": "耗时",
    },
}


def language_of_text(text: str) -> str:
    """The language of a text: Chinese when it holds Chinese characters.

    The agent has to speak without a model sometimes — when it abstains, it
    says so in its own words — and the language of the question is the best
    guess of the language of the answer.
    """
    for char in text or "":
        if "一" <= char <= "鿿":
            return "zh"
    return "en"


def text(key: str, language: str = "en") -> str:
    """The word of a key, in a language."""
    word = WORDS.get(key) or {}
    return word.get(language) or word.get("en") or key


def language_of(given: str = "") -> str:
    """The language of the words: what the user says, or what the machine speaks."""
    if given in ("en", "zh"):
        return given
    for name in ("LANG", "LC_ALL", "LANGUAGE"):
        value = str(os.environ.get(name, ""))
        if value.lower().startswith("zh"):
            return "zh"
        if value.lower().startswith("en"):
            return "en"
    return "en"
