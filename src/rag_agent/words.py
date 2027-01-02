"""The words of the command: English and Chinese.

Every word of the command exists in both languages, and the test asks for it.
"""

from __future__ import annotations

import os

LANGUAGES = ("en", "zh")
"""The languages the words of the house exist in.

Every word exists in both of them, and the test asks for it.
"""

WORDS: dict[str, dict[str, str]] = {
    "lang_option": {
        "en": "the language of the words of the command: en or zh",
        "zh": "命令输出的语言：en 或 zh",
    },
    "the_other_language": {
        "en": "中文",
        "zh": "English",
    },
    "the_page_is_for_the_world": {
        "en": ("the page is for the world: anyone who reaches {url} may ask it, and it costs what the models cost"),
        "zh": "页面对世界开放：能访问 {url} 的人都能提问，花的是模型的钱",
    },
    "indexed": {
        "en": "indexed {pieces} pieces of {documents} documents",
        "zh": "已索引 {documents} 篇文档，共 {pieces} 块",
    },
    "replace": {
        "en": "the collection is cut again: the pieces of the old cut go",
        "zh": "集合重新切：旧切法的块都去掉",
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
    "model_failed": {
        "en": "the model did not answer: {what}",
        "zh": "模型没有回答：{what}",
    },
    "the_answer_failed": {
        "en": "the answer failed: {what}",
        "zh": "回答失败了：{what}",
    },
    "degraded": {
        "en": "the answer is degraded: {what}",
        "zh": "回答已降级：{what}",
    },
    "pieces": {
        "en": "pieces",
        "zh": "块数",
    },
    "in_the_index": {
        "en": "in the index",
        "zh": "已经进了索引",
    },
    "not_in_the_index": {
        "en": "not in the index",
        "zh": "还没有进索引",
    },
    "the_page_is_at": {
        "en": "the page is at",
        "zh": "页面在",
    },
    "port_taken": {
        "en": "the port {port} is taken: something is already listening there (close it, or ask for another one with --port)",
        "zh": "端口 {port} 已经被占住了：那儿已经有一个在听着（关掉它，或者用 --port 换一个）",
    },
    "the_page_is_already_at": {
        "en": "the page is already at {url}",
        "zh": "页面已经在 {url}",
    },
    "the_page_is_stopped": {
        "en": "the page is stopped",
        "zh": "页面停了",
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
    "sync": {
        "en": "sync: write the documents of one collection into another one",
        "zh": "sync：把一个集合的文档写进另一个集合",
    },
    "the_collection_is_synced": {
        "en": "synced into {name}: {pieces} pieces of {documents} documents",
        "zh": "已同步进 {name}：{documents} 篇文档，共 {pieces} 块",
    },
    "the_collection_is_already": {
        "en": "already there: {count} documents",
        "zh": "那边已经有了：{count} 篇文档",
    },
    "the_same_collection": {
        "en": "the two collections are the same: a collection is not synced with itself",
        "zh": "两个集合是同一个：集合不跟自己同步",
    },
    "mirror": {
        "en": "mirror: write two collections together, so they do not drift apart",
        "zh": "mirror：让两个集合一起写，从此不再走散",
    },
    "the_mirror_of_the_collection": {
        "en": "the collection that is written together with this one; no name takes the mirror away",
        "zh": "与这个集合一起写的集合；不给名字就是取消镜像",
    },
    "the_mirror_is_set": {
        "en": "the collection {name} and the collection {other} are mirrors of each other: the documents that come later go into both",
        "zh": "集合 {name} 与集合 {other} 互为镜像：后来的文档同时进入两边",
    },
    "the_mirror_is_gone": {
        "en": "the collection {name} and the collection {other} are written apart from now on",
        "zh": "集合 {name} 与集合 {other} 从此各写各的",
    },
    "there_is_no_mirror": {
        "en": "the collection {name} has no mirror",
        "zh": "集合 {name} 没有镜像",
    },
    "mirror_of": {
        "en": "the mirror is {name}",
        "zh": "镜像是 {name}",
    },
    "mcp": {
        "en": "mcp: the tools of the agent, spoken to another client",
        "zh": "mcp：把代理的工具说给别的客户端",
    },
    "the_tool_search": {
        "en": "the pieces of the library that may answer a question",
        "zh": "资料库里可能回答一个问题的那些块",
    },
    "the_tool_lookup": {
        "en": "the piece of a document at a number",
        "zh": "一篇文档里第几块的那一块",
    },
    "the_tool_section": {
        "en": "the pieces of a section of a document",
        "zh": "一篇文档里一节的那些块",
    },
    "the_question": {
        "en": "the question",
        "zh": "问题",
    },
    "how_many_pieces": {
        "en": "how many pieces the answer gives",
        "zh": "回答给几块",
    },
    "the_document": {
        "en": "the document",
        "zh": "文档",
    },
    "the_number": {
        "en": "the number of the piece",
        "zh": "块的编号",
    },
    "the_path": {
        "en": "the path of the headings of the section",
        "zh": "这一节的标题路径",
    },
    "no_such_tool": {
        "en": "the agent has no tool called {name}",
        "zh": "代理没有叫 {name} 的工具",
    },
    "the_resources_of_the_agent": {
        "en": "the documents of the collection, one by one",
        "zh": "集合里的文档，一篇一篇",
    },
    "no_such_resource": {
        "en": "the agent has no resource called {uri}",
        "zh": "代理没有叫 {uri} 的资源",
    },
    "the_document_is_not_there": {
        "en": "the document is not in the collection",
        "zh": "这篇文档不在集合里",
    },
    "the_tool_wants_a_question": {
        "en": "the tool needs a question",
        "zh": "这个工具要一个问题",
    },
    "the_tool_wants_a_number": {
        "en": "the tool needs the number of a piece",
        "zh": "这个工具要一个块的编号",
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
    "collections": {
        "en": "collections: the collections of the index, and the model of each",
        "zh": "collections：索引里的各个集合，以及各自由什么模型做成",
    },
    "the_collections": {
        "en": "the collections of the index",
        "zh": "索引里的各个集合",
    },
    "no_collections": {
        "en": "the index holds no collection yet",
        "zh": "索引里还没有任何集合",
    },
    "collection_set": {
        "en": "the collection in use is now {name}",
        "zh": "现在使用的集合是 {name}",
    },
    "the_default": {
        "en": "the built-in default",
        "zh": "内置的默认值",
    },
    "no_such_collection": {
        "en": "the index holds no collection called {name}",
        "zh": "索引里没有叫 {name} 的集合",
    },
    "collection_mismatch": {
        "en": "the collection {name} was made by another model, and its vectors are not comparable: {what}",
        "zh": "集合 {name} 是别的模型做的，它的向量不可比：{what}",
    },
    "no_such_embedding": {
        "en": "the collection {name} was made by the model {model}, and the registry has no such model",
        "zh": "集合 {name} 是模型 {model} 做的，注册表里没有这个模型",
    },
    "the_comparison": {
        "en": "the two runs, side by side",
        "zh": "两轮跑分并排看",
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
    "refusal_cleaned": {
        "en": "the answer refused, and what it said after the refusal was taken out",
        "zh": "回答说了没有，拒答之后的话已从回答中去掉",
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
    "eval": {
        "en": "eval: the scores of the golden set",
        "zh": "eval：黄金集的分数",
    },
    "the_scores": {
        "en": "the scores of the questions, one class after the other",
        "zh": "这些问题的分数，一类一类地看",
    },
    "annotations_invalid": {
        "en": "the annotations were made against another cut: {count} questions are not scored",
        "zh": "标注是按另一种切法做的：{count} 个问题不计分",
    },
    "the_suites": {
        "en": "the failure suites",
        "zh": "失败分类套件",
    },
    "reading": {
        "en": "measure the reading of the documents",
        "zh": "量文档读出来是什么样",
    },
    "the_golden_of_the_reading": {
        "en": "the golden set of the readings",
        "zh": "读的黄金集",
    },
    "the_corpus_of_the_reading": {
        "en": "the folder of the documents that are read",
        "zh": "要读的文档所在的目录",
    },
    "the_readings_are_measured": {
        "en": "the readings are measured: {count} of {total} documents were here",
        "zh": "读数已经量过：{total} 份文档里有 {count} 份在这台机器上",
    },
    "nothing_was_measured": {
        "en": "no document was measured: a ruler that measures nothing is not a ruler",
        "zh": "一条也没有量到：量不到东西的尺子不算尺子",
    },
    "the_annotation_is_stale": {
        "en": "the annotation was made against another file: {count} documents are not scored",
        "zh": "标注是照着另一份文件做的：{count} 份文档不计分",
    },
    "the_reading_is_not_ok": {
        "en": "the reading is not what the document says: {count} documents",
        "zh": "读出来的不像文档本来的样子：{count} 份文档",
    },
    "agree": {
        "en": "let the two readers read the same page",
        "zh": "让两个读法读同一页",
    },
    "the_document_to_read_twice": {
        "en": "the document to read twice",
        "zh": "要读两遍的文档",
    },
    "the_pages_to_read": {
        "en": "the pages to read: a number, or a range like 1-10",
        "zh": "要读的页：页码，或 1-10 这样的范围",
    },
    "the_file_the_places_are_written_to": {
        "en": "the file the places are written to",
        "zh": "写这些地方的文件",
    },
    "there_is_only_one_reader": {
        "en": "there is only one reader on this machine: there is nothing to quarrel about",
        "zh": "这台机器上只有一个读法：没有东西可对质",
    },
    "the_document_has_no_scans": {
        "en": "the document has no scanned pages: there is nothing to quarrel about",
        "zh": "这份文档没有扫描的页：没有东西可对质",
    },
    "the_places_where_they_do_not_agree": {
        "en": "the two readers do not say the same thing in {count} places on {pages} pages",
        "zh": "两个读法在 {pages} 页里有 {count} 处说不一",
    },
    "reread": {
        "en": "cut the doubtful places out of the pages",
        "zh": "把可疑的地方从页上切下来",
    },
    "the_document_to_read_again": {
        "en": "the document to read again",
        "zh": "要再读一遍的文档",
    },
    "the_folder_the_pieces_are_written_to": {
        "en": "the folder the pieces are written to",
        "zh": "写这些块的文件夹",
    },
    "the_doubtful_places": {
        "en": "the doubtful places: {count} on {pages} pages",
        "zh": "可疑的地方：{pages} 页里有 {count} 处",
    },
    "the_doubts_of_the_code": {
        "en": "the doubts the code found: {count}",
        "zh": "代码找到的疑点：{count} 处",
    },
    "the_pieces_of_the_places": {
        "en": "the pieces the places make: {count}",
        "zh": "这些地方切成的块：{count} 块",
    },
    "the_pieces_are_written": {
        "en": "the pieces are written to {folder}",
        "zh": "这些块写到了 {folder}",
    },
    "the_door": {
        "en": "the door",
        "zh": "门",
    },
    "reread_set": {
        "en": "the door is {door}",
        "zh": "门是{door}",
    },
    "the_door_is_open": {
        "en": "open",
        "zh": "开着的",
    },
    "the_door_is_shut": {
        "en": "shut",
        "zh": "关着的",
    },
    "the_door_is_opened": {
        "en": "ask the model that sees about the pieces (it costs money)",
        "zh": "让看图的模型再看一遍那些块（要花钱）",
    },
    "what_the_model_that_sees_said": {
        "en": "what the model that sees said of the pieces:",
        "zh": "看图的模型对那些块说了什么：",
    },
    "the_money_of_the_reading": {
        "en": "the money of the reading",
        "zh": "这一遍读的钱",
    },
    "the_money_of_the_reading_is_unknown": {
        "en": "the money of the reading is unknown: the model has no price",
        "zh": "这一遍读的钱是未知的：这个模型没有价",
    },
    "the_sentences_that_stayed": {
        "en": "sentences",
        "zh": "句子还在",
    },
    "the_titles": {
        "en": "titles",
        "zh": "标题",
    },
    "the_tables": {
        "en": "tables",
        "zh": "表",
    },
    "the_breaks": {
        "en": "cut in two",
        "zh": "断在半句上",
    },
    "the_letters": {
        "en": "letters",
        "zh": "字",
    },
    "the_reading_is_right": {
        "en": "as it should be",
        "zh": "像该有的样子",
    },
    "the_reading_is_wrong": {
        "en": "not as it should be",
        "zh": "不像该有的样子",
    },
    "the_document_is_not_here": {
        "en": "not here",
        "zh": "不在这台机器上",
    },
    "suite_pass": {
        "en": "passed",
        "zh": "通过",
    },
    "suite_fail": {
        "en": "failed",
        "zh": "没通过",
    },
    "suite_todo": {
        "en": "not built yet",
        "zh": "还没做",
    },
    "the_baseline": {
        "en": "the baseline of the scores",
        "zh": "分数的基线",
    },
    "the_floors": {
        "en": "the hard line the scores may not go under",
        "zh": "分数不能越过的硬底线",
    },
    "regression": {
        "en": "the score fell against the baseline",
        "zh": "分数比基线退步了",
    },
    "the_run_is_over": {
        "en": "the questions of the run: {count}",
        "zh": "这次跑的问题：{count}",
    },
    "the_golden_is_empty": {
        "en": "the golden set is empty, or the corpus has no document",
        "zh": "黄金集是空的，或者语料里没有文档",
    },
    "config": {
        "en": "config: the settings of the agent, and where they come from",
        "zh": "config：代理的配置，以及它们来自哪一层",
    },
    "the_config": {
        "en": "the configuration of the agent",
        "zh": "代理的配置",
    },
    "home": {
        "en": "home",
        "zh": "家目录",
    },
    "settings": {
        "en": "settings",
        "zh": "设置文件",
    },
    "index": {
        "en": "index",
        "zh": "索引",
    },
    "registry": {
        "en": "registry of the layer",
        "zh": "模型层的注册表",
    },
    "the_roles": {
        "en": "the model of every role, and the layer that decided it",
        "zh": "每个角色的模型，以及是哪一层定的",
    },
    "no_such_role": {
        "en": "there is no role called '{role}'",
        "zh": "没有叫 '{role}' 的角色",
    },
    "no_such_model": {
        "en": "the registry has no model called '{name}'",
        "zh": "注册表里没有叫 '{name}' 的模型",
    },
    "role_set": {
        "en": "the role '{role}' is now '{name}'",
        "zh": "角色 '{role}' 现在是 '{name}'",
    },
    "cannot_read": {
        "en": "the document was not read: {what}",
        "zh": "文档没有读进来：{what}",
    },
    "the_body_is_too_big": {
        "en": "the request is bigger than the page can take ({size})",
        "zh": "请求比页面能接下的还大（{size}）",
    },
    "the_document_is_being_read": {
        "en": "the document is being read",
        "zh": "文档正在读",
    },
    "the_document_is_being_parsed": {
        "en": "the document is being parsed — the page comes back for it by itself",
        "zh": "文档正在解析——页面会自己回来取",
    },
    "the_page_is_being_read": {
        "en": "the page is being read: page {done} of {total}",
        "zh": "正在读第 {done} 页，共 {total} 页",
    },
    "the_document_is_being_cut": {
        "en": "the document is being cut into pieces",
        "zh": "文档正在切成碎片",
    },
    "the_pieces_are_being_asked": {
        "en": "the pieces are being asked of the model: {done} of {total}",
        "zh": "正在向模型要这 {done} 块，共 {total} 块",
    },
    "the_document_is_read": {
        "en": "the document is read: {count} pieces",
        "zh": "文档读好了：{count} 块",
    },
    "the_words_of_the_parse_are_used": {
        "en": "the words of the parse are used: the document is not read again",
        "zh": "用上解析读到的词：文档不再读一遍",
    },
    "reading_the_document": {
        "en": "reading {name}",
        "zh": "正在读 {name}",
    },
    "reading_the_page": {
        "en": "reading {name}: page {done} of {total}",
        "zh": "正在读 {name}：第 {done} 页，共 {total} 页",
    },
    "not_read": {
        "en": "not read: {count} documents",
        "zh": "没有读进来：{count} 篇文档",
    },
    "pages_not_read": {
        "en": "not read: {count} pages",
        "zh": "没有读出来：{count} 页",
    },
    "scan_notice": {
        "en": (
            "scan pages: {pages}. the words of them are inside a picture, and reading them "
            "needs the OCR program {program} and the extra {extra}"
        ),
        "zh": "扫描件：第 {pages} 页。它们的字在图片里，读它们要靠 OCR 程序 {program} 和 extra {extra}",
    },
    "picture_notice": {
        "en": ("pictures not read: pages {pages}. the model of the role {role} of the registry would read them"),
        "zh": ("没有读出来的图片：第 {pages} 页。读它们要靠注册表里角色 {role} 的模型"),
    },
    "pictures_not_read": {
        "en": ("pictures not read: {count} of them. the model of the role {role} of the registry would read them"),
        "zh": ("没有读出来的图片：{count} 张。读它们要靠注册表里角色 {role} 的模型"),
    },
    "pictures_seen": {
        "en": (
            "read by the model that sees: {count} of the pictures. the words of them come from a picture, "
            "and a picture is read by guessing, so they may be wrong"
        ),
        "zh": ("由看图的模型读出：{count} 张图片。它们的字来自图片，图片是靠猜读的，所以可能认错了"),
    },
    "embedded_notice": {
        "en": ("objects of the document not read: {count} of them. they are files of their own"),
        "zh": ("文档里没有读出来的嵌入文件：{count} 个。它们是各自的文件"),
    },
    "unreadable_notice": {
        "en": ("words not read: {count} of them"),
        "zh": ("没有读出来的词：{count} 处"),
    },
    "the_guessed_letters": {
        "en": "guessed letters",
        "zh": "猜出来的字",
    },
    "the_pages_of_the_titles": {
        "en": "pages of the titles",
        "zh": "标题的页码",
    },
    "reread_notice": {
        "en": "the reader at the door read {count} places again: its words are guesses",
        "zh": "门口的读者又读了一遍 {count} 处：它的话是猜的",
    },
    "guessed_notice": {
        "en": (
            "guessed words: {count} letters on pages {pages}. the program was not sure of them, so they may be wrong"
        ),
        "zh": "猜出来的字：第 {pages} 页共 {count} 个。程序对它们没有把握，所以可能认错了",
    },
    "ocr_notice": {
        "en": (
            "read by the OCR program {program}: pages {pages}. the words of them come from a picture, "
            "and a picture is read by guessing, so they may be wrong"
        ),
        "zh": "由 OCR 程序 {program} 读出：第 {pages} 页。它们的字来自图片，图片是靠猜读的，所以可能认错了",
    },
    "seen_notice": {
        "en": (
            "read by the model that sees: pages {pages}. the words of them come from a picture, "
            "and a picture is read by guessing, so they may be wrong"
        ),
        "zh": "由看图的模型读出：第 {pages} 页。它们的字来自图片，图片是靠猜读的，所以可能认错了",
    },
    "reason_no_program": {
        "en": (
            "the reason: the OCR program {program} is not on this machine: it was looked for in the path "
            "of the process and in the bin of the environment. the user may pin it: "
            "rag-agent config set ocr_program /path/to/{program}"
        ),
        "zh": (
            "原因：OCR 程序 {program} 不在这台机器上：它在进程的路径里找过，也在环境的 bin 里找过。"
            "用户可以钉住它：rag-agent config set ocr_program /path/to/{program}"
        ),
    },
    "reason_no_extra": {
        "en": "the reason: the rasterizer of a page is not installed",
        "zh": "原因：机器上没有装栅格化器",
    },
    "reason_no_answer": {
        "en": "the reason: the OCR program did not answer",
        "zh": "原因：OCR 程序没有回答",
    },
    "reason_no_words": {
        "en": "the reason: the OCR program found no words in it",
        "zh": "原因：OCR 程序没认出字",
    },
    "reason_no_few": {
        "en": (
            "the reason: the OCR program found too little to be words: the page is a picture, "
            "and the model that sees would read it"
        ),
        "zh": "原因：OCR 程序认出的字太少，这一页是一张图，读它要靠看图的模型",
    },
    "reason_no_model": {
        "en": "the reason: there is no model that sees",
        "zh": "原因：没有能看图的模型",
    },
    "reason_no_vision": {
        "en": "the reason: the model that sees did not answer",
        "zh": "原因：看图的模型没有回答",
    },
    "reason_no_picture": {
        "en": "the reason: the picture could not be taken out of the document",
        "zh": "原因：图片从文档里取不出来",
    },
    "reason_no_tiny": {
        "en": "the reason: the picture is too small to be read",
        "zh": "原因：图片太小，读不出来",
    },
    "reason_no_office": {
        "en": "the reason: the office of the machine is not there, and it is LibreOffice that draws",
        "zh": "原因：机器上没有 office，画图的是 LibreOffice",
    },
    "reason_no_object": {
        "en": "the reason: the file the document carries could not be read",
        "zh": "原因：文档里带的那个文件读不出来",
    },
    "reason_no_font": {
        "en": "the reason: a font of the document did not say what its characters are",
        "zh": "原因：文档里的一个字体没说它的字符是什么",
    },
    "reason_no_reader": {
        "en": "the reason: there is no reader of the pictures: the door is shut",
        "zh": "原因：没有读图的读者：门是关着的",
    },
    "can_do": {
        "en": "can do",
        "zh": "能做的角色",
    },
    "price_known": {
        "en": "the price of the model is known",
        "zh": "该模型有价格",
    },
    "the_price_is_known": {
        "en": "the price is known",
        "zh": "价格已知",
    },
    "the_price_is_unknown": {
        "en": "the price is unknown",
        "zh": "价格未知",
    },
    "price_unknown": {
        "en": "the price of the model is unknown: the money of its calls is unknown",
        "zh": "该模型没有价格：它的调用花费未知",
    },
    "no_such_run": {
        "en": "there is no run in '{path}'",
        "zh": "'{path}' 里没有跑过的记录",
    },
    "the_run_is_empty": {
        "en": "the run has no question that the golden set still knows",
        "zh": "这次跑的记录里，黄金集已经不认识任何一道题了",
    },
    "no_common_question": {
        "en": "the run and the baseline have no question in common: the line of the baseline is not checked",
        "zh": "这次跑和基线没有一道题是同一道：基线那一关没有得查",
    },
    "too_busy": {
        "en": "the page is answering as many questions as it may: ask again in a moment",
        "zh": "页面正在回答它能回答的那么多问题：请过一会儿再问",
    },
    "citation_ok": {
        "en": "the name points at a piece of the library",
        "zh": "这个名字指向库里的一块资料",
    },
    "citation_bad": {
        "en": "the name points at nothing",
        "zh": "这个名字什么也不指向",
    },
    "the_knobs": {
        "en": "the numbers of the search",
        "zh": "检索的数字",
    },
    "program_set": {
        "en": "the path of the program {name} is now {value}",
        "zh": "程序 {name} 的路径现在是 {value}",
    },
    "knob_set": {
        "en": "the number {name} is now {value}",
        "zh": "数字 {name} 现在是 {value}",
    },
    "fewer_dots_fewer_words": {
        "en": "a page drawn with fewer dots has fewer words: the small letters are the first to go",
        "zh": "点少了字就少了：小字最先没有",
    },
    "bad_knob": {
        "en": "the number {name} does not take the value {value}",
        "zh": "数字 {name} 不接受值 {value}",
    },
    "gone_documents": {
        "en": "the documents whose file is gone were taken out of the index: {count}",
        "zh": "文件已经不在的文档被从索引里取走了：{count} 篇",
    },
    "judge": {
        "en": "judge",
        "zh": "裁判",
    },
    "the_judge": {
        "en": "the judge: {name} (the family {family})",
        "zh": "裁判：{name}（家族 {family}）",
    },
    "the_family": {
        "en": "the family",
        "zh": "家族",
    },
    "no_judge": {
        "en": "the registry has no model that could judge the answers: a judge is a model that is not the one that writes them",
        "zh": "注册表里没有能当裁判的模型：裁判是另一个模型，不是写回答的那个",
    },
    "judge_is_the_writer": {
        "en": "the judge cannot be used: {what}",
        "zh": "裁判用不了：{what}",
    },
    "judge_set": {
        "en": "the judge is now {name}",
        "zh": "裁判现在是 {name}",
    },
    "compress": {
        "en": "compress",
        "zh": "压缩",
    },
    "compress_set": {
        "en": "the model that compresses the talk is now {name}",
        "zh": "压缩对话的模型现在是 {name}",
    },
    "the_compressor": {
        "en": "the compression is done by another model than the one that writes the answer (the family {family})",
        "zh": "压缩由另一个模型完成，不是写回答的那个（家族 {family}）",
    },
    "judge_failures": {
        "en": "the judge did not answer {count} questions: their faithfulness is unknown",
        "zh": "裁判有 {count} 道题没有回答：这些题的忠实度是未知",
    },
    "unfaithful_claims": {
        "en": "{count} questions have a claim that the pieces do not back",
        "zh": "{count} 道题里有一条资料撑不住的结论",
    },
    "the_models_of_the_page": {
        "en": "the models of the page",
        "zh": "页面用的模型",
    },
    "chat_model": {
        "en": "chat",
        "zh": "对话",
    },
    "rerank_model": {
        "en": "rerank",
        "zh": "重排",
    },
    "embedding_model": {
        "en": "embedding",
        "zh": "嵌入",
    },
    "vision_model": {
        "en": "vision",
        "zh": "看图",
    },
    "save": {
        "en": "save",
        "zh": "保存",
    },
    "the_registry_decides": {
        "en": "the registry decides",
        "zh": "由注册表决定",
    },
    "model_saved": {
        "en": "the model of the role '{role}' is now '{name}'",
        "zh": "角色 '{role}' 的模型现在是 '{name}'",
    },
    "the_settings_written": {
        "en": "written to {path}",
        "zh": "已写入 {path}",
    },
    "the_command_line_reads_it": {
        "en": "the command line reads this file too",
        "zh": "命令行也读这一份文件",
    },
    "no_vectors_yet": {
        "en": "this model has no vectors yet: ingest a document with it first",
        "zh": "这个模型还没有向量：先用它摄取一次文档",
    },
    "the_ingest_command": {
        "en": "rag-agent ingest <directory> --embedding {name}",
        "zh": "rag-agent ingest <目录> --embedding {name}",
    },
    "collections_of_model": {
        "en": "collections: {names}",
        "zh": "集合：{names}",
    },
    "no_collection_yet": {
        "en": "no collection yet",
        "zh": "还没有集合",
    },
    "source_user": {
        "en": "you",
        "zh": "用户",
    },
    "source_registry": {
        "en": "the registry",
        "zh": "注册表",
    },
    "source_none": {
        "en": "nobody",
        "zh": "没有",
    },
    "the_collection_of_the_page": {
        "en": "the collection of the page",
        "zh": "页面所在的集合",
    },
    "the_page_has_its_own_collection": {
        "en": "the page was started with --collection: the setting of the file is not used here",
        "zh": "页面以 --collection 启动：文件里的设置在这里不生效",
    },
    "not_in_the_registry": {
        "en": "the registry has no model called '{name}': nothing was written",
        "zh": "注册表里没有叫 '{name}' 的模型：什么也没有写",
    },
    "the_family_of_the_model": {
        "en": "family: {family}",
        "zh": "家族：{family}",
    },
    "the_history": {
        "en": "the history of the answers",
        "zh": "回答的历史",
    },
    "the_new_conversation": {
        "en": "a new conversation",
        "zh": "新对话",
    },
    "the_history_is_empty": {
        "en": "nothing has been asked yet",
        "zh": "还没有问过",
    },
    "the_turns_of_the_conversation": {
        "en": "turns",
        "zh": "轮",
    },
    "the_turn_of_the_conversation": {
        "en": "turn",
        "zh": "轮",
    },
    "the_conversation_is_named": {
        "en": "the conversation is named {name}",
        "zh": "这场对话的名字是 {name}",
    },
    "the_questions_of_a_sitting": {
        "en": "the questions of one sitting",
        "zh": "一次坐下里问的问题",
    },
    "the_conversation": {
        "en": "the conversation",
        "zh": "对话",
    },
    "the_turn_is_read": {
        "en": "the turn being read",
        "zh": "回看的一轮",
    },
    "no_such_turn": {
        "en": "no turn of that name is in the history",
        "zh": "历史里没有这一轮",
    },
    "the_relevance": {
        "en": "relevance",
        "zh": "关联性",
    },
    "the_confidence": {
        "en": "confidence",
        "zh": "置信度",
    },
    "the_vector_score": {
        "en": "vector",
        "zh": "向量",
    },
    "the_word_score": {
        "en": "words",
        "zh": "词路",
    },
    "the_scores_are_not_probabilities": {
        "en": "the relevance is the score of the reranker; the confidence is the share of the ceiling the two roads hold. The scores order the pieces; they are not probabilities.",
        "zh": "关联性是重排模型给的分数；置信度是两条路握住的上限的份额。分数用来排序，不是概率。",
    },
    "the_pieces_of_the_turn": {
        "en": "the pieces behind it",
        "zh": "这一轮背后的资料块",
    },
    "the_documents_of_the_turn": {
        "en": "the documents of this turn:",
        "zh": "这一轮用到的文档：",
    },
    "the_piece_spoke_for_itself": {
        "en": "this piece spoke for itself",
        "zh": "这块自己开口了",
    },
    "the_time": {
        "en": "time",
        "zh": "时间",
    },
    "the_cost_is_unknown": {
        "en": "cost unknown",
        "zh": "花费未知",
    },
    "the_documents_page": {
        "en": "documents",
        "zh": "文档",
    },
    "back_to_the_talk": {
        "en": "back to the talk",
        "zh": "回到对话",
    },
    "bring_a_document": {
        "en": "bring a document",
        "zh": "拿一份文档进来",
    },
    "parse": {
        "en": "parse",
        "zh": "解析",
    },
    "the_original": {
        "en": "the original",
        "zh": "原文",
    },
    "the_original_waits": {
        "en": "bring a document: its words will be here",
        "zh": "拿一个文档进来：它的原文会在这里",
    },
    "the_parsed": {
        "en": "the document after the cut",
        "zh": "解析后的文档",
    },
    "the_parsed_waits": {
        "en": "bring a document: the pieces it is cut into will be here",
        "zh": "拿一个文档进来：它切成的块会在这里",
    },
    "the_pieces_of_the_document": {
        "en": "the document was cut into these pieces; each of them is what the search finds",
        "zh": "文档被切成了这些块；每一块都是检索找得到的东西",
    },
    "delete": {
        "en": "delete",
        "zh": "删除",
    },
    "delete_it": {
        "en": "delete it",
        "zh": "删掉它",
    },
    "keep_it": {
        "en": "keep it",
        "zh": "留着它",
    },
    "delete_this_document": {
        "en": "delete this document?",
        "zh": "删掉这份文档？",
    },
    "the_file_goes_and_its_pieces_leave": {
        "en": "the file goes, and its pieces leave the index",
        "zh": "文件会走，它的块会离开索引",
    },
    "the_link_goes_and_its_pieces_leave": {
        "en": "the link goes, and its pieces leave the index; the file it points at is left alone",
        "zh": "链接会走，它的块会离开索引；它指着的文件不动",
    },
    "the_document_is_gone": {
        "en": "the document is gone: the file and its pieces are away",
        "zh": "文档没了：文件和它的块都走了",
    },
    "the_link_is_gone": {
        "en": "the document is gone: the link and its pieces are away; the file it pointed at is left alone",
        "zh": "文档没了：链接和它的块都走了；它指着的文件不动",
    },
    "the_document_goes_into_the_index": {
        "en": "the document goes into the index",
        "zh": "文档正在写进索引",
    },
    "about_the_read": {
        "en": "the read of the document",
        "zh": "文档的读取",
    },
    "about_the_index": {
        "en": "the write into the index",
        "zh": "写进索引",
    },
    "about_the_deletion": {
        "en": "the deletion of the document",
        "zh": "文档的删除",
    },
    "about_the_document": {
        "en": "the document",
        "zh": "文档",
    },
    "the_document_is_being_deleted": {
        "en": "the document is being deleted",
        "zh": "文档正在删除",
    },
    "close": {
        "en": "close",
        "zh": "关闭",
    },
    "the_uploads": {
        "en": "the documents you brought",
        "zh": "你拿进来的文档",
    },
    "the_page_before": {
        "en": "the page before",
        "zh": "上一页",
    },
    "the_next_page": {
        "en": "the next page",
        "zh": "下一页",
    },
    "the_page_of_the_list": {
        "en": "page {n} of {m}",
        "zh": "第 {n} 页，共 {m} 页",
    },
    "nothing_uploaded": {
        "en": "no document was brought yet",
        "zh": "还没有拿进来过文档",
    },
    "nothing_to_read": {
        "en": "there is nothing to read: choose a file, paste a text, or write the path of a file",
        "zh": "没有可读的东西：选一个文件、贴一段文字，或者写一个文件的路径",
    },
    "the_file_is_not_there": {
        "en": "the file '{name}' is not there",
        "zh": "文件 '{name}' 不在那里",
    },
    "write_into_the_index": {
        "en": "write it into the index",
        "zh": "写进索引",
    },
    "the_ingest_costs": {
        "en": "writing it into the index asks the embedding model: it costs money, and a model without a price has an unknown cost",
        "zh": "写进索引要问嵌入模型：要花钱，没有价格的模型花费未知",
    },
    "talk": {
        "en": "ask a question after a question: the talk is remembered",
        "zh": "一问接一问地提问：这场对话会被记住",
    },
    "the_state_of_the_talk": {
        "en": "the state of the talk",
        "zh": "这场对话的状态",
    },
    "the_cost_of_the_judge": {
        "en": "cost of the judge",
        "zh": "裁判的花费",
    },
    "the_cost_of_the_judge_is_unknown": {
        "en": "cost of the judge unknown",
        "zh": "裁判的花费未知",
    },
    "the_session_of_the_page": {
        "en": "session: {name}",
        "zh": "会话：{name}",
    },
    "the_session_of_the_page_hint": {
        "en": "the talk of the command line goes on with this name: rag-agent talk --session {name}",
        "zh": "命令行的对话用这个名字接着说：rag-agent talk --session {name}",
    },
    "the_same_name_twice": {
        "en": "the two names are the same: a model cannot be compared with itself",
        "zh": "两个名字是同一个：模型不能跟自己比",
    },
    "the_talk_of_the_session": {
        "en": "the talk of the session {name}: it is written down, and the next talk goes on",
        "zh": "会话 {name} 的这场对话：它写下来了，下一场接着说",
    },
    "no_compression": {
        "en": "the talk was not compressed: the model did not answer, and the turns stay as they are",
        "zh": "这场对话没有被压缩：模型没有回答，各轮还是原样留着",
    },
    "no_state": {
        "en": "the talk was not compressed: the model wrote no state",
        "zh": "这场对话没有被压缩：模型没有写下状态",
    },
    "the_piece_of_the_citation": {
        "en": "the piece behind the citation",
        "zh": "引用出处的那一块",
    },
    "the_piece_before": {
        "en": "the piece before it",
        "zh": "它前面的一块",
    },
    "the_piece_after": {
        "en": "the piece after it",
        "zh": "它后面的一块",
    },
    "the_context_of_the_piece": {
        "en": "the context of the piece",
        "zh": "这一块的上下文",
    },
    "the_pieces_of_this_document": {
        "en": "the pieces of this document",
        "zh": "这份文档的块",
    },
    "the_original_file": {
        "en": "the original file",
        "zh": "原文文件",
    },
    "the_document_page": {
        "en": "the page of the document",
        "zh": "文档页",
    },
    "the_piece_is_not_there": {
        "en": "there is no piece with this name",
        "zh": "没有叫这个名字的块",
    },
    "the_file_is_gone": {
        "en": "the file is not there any more",
        "zh": "文件已经不在那里了",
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
    if given in LANGUAGES:
        return given
    for name in ("LANG", "LC_ALL", "LANGUAGE"):
        value = str(os.environ.get(name, ""))
        if value.lower().startswith("zh"):
            return "zh"
        if value.lower().startswith("en"):
            return "en"
    return "en"
