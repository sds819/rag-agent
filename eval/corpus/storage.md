# 存储设计

存储是一个 SQLite 文件，schema 版本是 3。库里有六张表：collection、document、
chunk、chunk_fts、embedding_cache 和 run。

## 集合

集合（collection）是一组文档的容器，它绑在做出那些向量的模型上。
collection 表记着 embedding_model、dims 和 chunker 三个指纹。维度或切块器
不匹配的时候，绑定会明确报错，而不是悄悄写坏向量。

每个进程默认有一个集合，叫 default。切换集合用 `--collection NAME`。

## 文档与增量

document 表记着正文的哈希和修改时间。入库的时候先算指纹：指纹没变就跳过
嵌入，指纹变了就先删后写。只有变化的那一个文件被重新嵌入。

## 块

chunk 表是切块的产物。一个文档先切成结构树，再切成 token 级的子块：子块约
160 token，父块约 800 token。子块参与检索，父块不参与检索，只在装配上下文
的时候作为上下文带上来。

chunk 表记着：ordinal（块在文档里的次序）、title（标题路径）、text、
token_count、search_text、content_hash、header 和 vector。

块的名字是稳定的：identifier 是 collection、source 和 ordinal 的哈希的前六位。
同一个块在重建索引之后还是同一个名字，所以引用不会因为重建而失效。

## 全文索引

chunk_fts 是 FTS5 虚表。中文在入库和查询时都走同一个 search_text 函数：
CJK 字符变成两字一组（bigram），所以中文问题也能命中中文块。

## 嵌入缓存

embedding_cache 表记着 content_hash 和向量。同一段文字在一批里只嵌入一次，
重建索引时也只嵌入没有缓存的那一段。
