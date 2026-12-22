"""The cut of a document of the third shape: the Chinese, the code, the table.

The three hard lines of the milestone are here: the pieces of a Chinese
document are worth about a hundred and sixty tokens and not eight hundred
characters; a Chinese question finds a Chinese piece; and a code block or a
table is never cut in half.
"""

from rag_agent.chunk import CHILD
from rag_agent.index import Indexer
from rag_agent.store import Store
from tests.rag_agent.fakes import FakeEmbedder

CHINESE = """# 重排模型

重排模型（rerank）位于检索栈的第二层。第一层是 BM25 与稠密向量并行的召回，
第二层是重排模型读候选块并给出相关性分数。第三层是上下文装配。

# 嵌入模型

嵌入模型把文本变成向量。索引里的向量是 float32 且已归一化，所以余弦相似度退化成点积。
"""


def test_the_pieces_of_a_chinese_document_are_worth_tokens(tmp_path):
    """Two thousand characters of Chinese are not eight hundred characters of a piece."""
    store = Store(tmp_path / "index.db")
    indexer = Indexer(store, FakeEmbedder())

    indexer.add_text("doc.md", "。".join("这是一个很长的句子" * 12 for _ in range(20)))

    pieces = store.search([1.0, 0.0, 0.0, 0.0], 100)
    assert pieces
    rows = store.conn.execute("SELECT token_count FROM chunk WHERE ordinal >= 0").fetchall()
    assert rows
    assert all(int(row[0]) <= CHILD for row in rows)


def test_a_chinese_question_finds_a_chinese_piece(tmp_path):
    """The words of a question are cut the way the words of a document are."""
    store = Store(tmp_path / "index.db")
    Indexer(store, FakeEmbedder()).add_text("doc.md", CHINESE)

    hits = store.search_bm25("重排", 5)

    assert hits
    assert "重排" in hits[0][0].text


def test_a_code_block_is_not_cut_in_the_index(tmp_path):
    """The pieces of the index keep the code whole."""
    code = "\n".join(f"print({at})" for at in range(60))
    store = Store(tmp_path / "index.db")

    Indexer(store, FakeEmbedder()).add_text("doc.md", f"# Title\n\n```python\n{code}\n```\n")

    rows = store.conn.execute("SELECT text FROM chunk WHERE ordinal >= 0").fetchall()
    assert len(rows) == 1
    assert code in str(rows[0][0])


def test_a_table_is_not_cut_in_the_index(tmp_path):
    """The pieces of the index keep the table whole."""
    table = "\n".join(f"| a | b | {at} |" for at in range(60))
    store = Store(tmp_path / "index.db")

    Indexer(store, FakeEmbedder()).add_text("doc.md", f"# Title\n\n{table}\n")

    rows = store.conn.execute("SELECT text FROM chunk WHERE ordinal >= 0").fetchall()
    assert len(rows) == 1
    assert table in str(rows[0][0])
