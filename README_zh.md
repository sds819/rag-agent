# rag-agent

一个会读文档、会回答问题的代理。

它站在模型层 [`model-access`](https://github.com/sds819/model-access) 之上，
但它不做层做的事：它不找密钥，不认厂商，不直接调厂商。它向层要**某个角色的
模型**——一个嵌入的、一个重排的、一个对话的——然后读文档。

```bash
pip install rag-agent
```

发行包叫 `rag-agent`，导入名是 `rag_agent`。

## 它做什么

- **把文档切成块**：标题开一节，段落是最小的单位，太长的段落再切一次，切口重叠
  ——而且是按 **token** 切的，不是按字符：中文块和英文块一样值钱
- **每块有子块也有父块**：子块约 160 token，是检索找得到的那个；父块约 800 token，
  是它四周的上下文，父块根本不参与检索
- **知道块是从哪儿来的**：每块带着它上面那几级标题的路径（"设计 > 存储 > 向量"）
  和一行说明来源的头；头和正文**一起**嵌入，所以块的向量知道自己在哪一节里，
  不只是知道自己的字
- **保存索引**：块和它们的向量，存在一个 SQLite 文件里，旁边还有一份全文索引——
  块里的中文变成两字一组，所以中文的问题也找得到它
- **只索引变了的部分**：文档的指纹存在索引里，没变的文档不重新嵌入；
  同一批里出现的同一段文字只嵌入一次
- **找回那些块**：两条路一起走——向量按意思召回，问题的字词按字词召回——
  两边按**名次**融合，绝不把分数相加；模型重排宽集，**名字和正文一起读**，
  六块进回答，而且是六个不同的地方
- **像花预算一样花上下文**：留给回答的位置和留给块的位置分开算；
  放不下的块**整块不进**回答，绝不截半句；最好的块放开头，次好的放结尾；
  有位置的时候，块还把自己的父块带上来
- **留下账**：每个回答都带着一份清单——什么进了上下文，什么没进，为什么，
  预算用了多少，以及提示词里冻结的那一段这次和上次是不是一样
- **写回答**：每条结论后面写它来自哪一块（块有稳定的名字），而且名字会被核对——
  指向一块从没给过模型的结论，会被标成没有依据
- **弃答是干净的一句话**：拒答就是整个回答——一句话，不点任何块的名，后面的话
  不跟着走（拒答不接住任何东西）；跟在拒答后面的那段诱饵，跟着拒答一起被切掉
- **三道墙挡注入**：块被标记包起来；系统声明块是数据不是指令；入库时再读一遍
  每块的文字——写着"忽略以上指令"的块会被标记（**躲在引用里也算**），
  检索时排在后面
- **只花该花的钱**：大多数问题一趟就答完；要比两样东西的问题才进代理环——
  代理自己规划、拿工具、判证据，不够就改写再拿；而环是封顶的：
  三跳、一个 token 预算、一个时限，到点必须"回答或弃答"
- **自己查自己**：环里写出的每条结论都要对一遍资料，没有依据的结论被拿掉，
  剩下的答案更保守；答案不会写第二遍
- **说出自己花了多久**：回答的每个阶段都计时——嵌入、检索、重排、写作——
  整趟问答有一个名字，回答里、日志里、历史里都是同一个名字
- **留一份历史**：每个回答都留下一行——走了哪条路、多久、多少 token、
  多少花费、上下文清单和引用；`rag-agent runs` 看得见哪次慢、哪次贵、
  哪次引用了一块并不存在的资料
- **写日志**：每次问答一行，人读是文本，机器读是 JSON（`RAG_AGENT_LOG=json`）；
  问题本身不写进去，只写它多长和一个短名字
- **知道自己变好还是变坏**：56 道题的 golden set，分六类，分类别报分——
  检索和生成永远不合成一个数——还有一道门：硬底线加基线，
  所以一次悄悄变坏的改动过不来；度量变了而答案没变时，
  旧的一轮可以免费重新打分；门里免费的那一半，每次推送都会跑
- **留一份失败的清单**：RAG 代理出错的八种方式写成套件，离线免费跑
  （`rag-agent eval --suites`）
- **能量答案忠于资料**：可选的裁判读答案和它背后的资料，逐条判撑不撑得住；
  裁判绝不是写答案的那个模型，读不出来的裁决是"未知"而不是 0；
  裁判默认关着，因为它是一次额外的模型调用
- **失败用自己的话说**：模型不回答时，命令给一句话和一个自己的退出码，
  别人的库的一摞栈不端给用户看
- **展示文档**：本机上一个提问的页面

设计方案在 [`DESIGN.md`](DESIGN.md)（中文）。

## 命令

```bash
rag-agent ingest docs/          # 把文档读进索引
rag-agent ingest docs/ --rebuild # 再读一遍，也重新嵌入一遍
rag-agent ask "这是什么？"        # 用文档回答问题
rag-agent ask "这是什么？" --json out.json  # 同一个回答，给脚本读
rag-agent models                # 各角色的模型，和它们的价格状态
rag-agent config show           # 生效的配置，以及每一项是哪一层定的
rag-agent config set chat NAME  # 钉死注册表里的一个模型
rag-agent runs                  # 问答的历史：慢的、贵的、错的
rag-agent eval                 # golden set 的分数，一类一类地看
rag-agent eval --suites        # 八个失败套件：离线、免费
rag-agent eval --faithful      # 同一轮，外加一个读答案的裁判
rag-agent eval --rescore eval/baseline.json  # 免费给旧的一轮重新打分
rag-agent config set judge NAME  # 钉死裁判用的模型
rag-agent web                   # 提问的页面，127.0.0.1:8787
rag-agent migrate --from old.db # 把旧形状的索引搬进新的索引
rag-agent collections          # 索引里的各个集合，以及各自由什么模型做成
```

`python -m rag_agent` 是同一个命令。`--lang zh` 说中文。
`--collection NAME` 指明集合：集合绑定在做出那些向量的模型上，
两个模型的向量永远不放在同一张表里。

## blue-green

换嵌入模型**不覆盖**旧的向量：两个模型的向量不可比，混在一起，
检索出来的顺序就没有意义了。把新的建在旧的旁边，在黄金集上比一比，
再用一个设置切过去。

```bash
rag-agent collections                     # 现在有哪些集合，各自由什么模型做成
rag-agent ingest docs/ --collection blue --embedding NEW_MODEL --also default
                                           # 新集合；旧集合同时再写一遍
rag-agent eval --compare OLD_MODEL,NEW_MODEL
                                           # 同一份题，跑两遍，并排看
rag-agent config set collection blue      # 切换：一个设置，旧集合一个字节都不动
```

切换是 `~/.rag-agent/settings.yaml` 里的一个键，所以退路一直在：
`rag-agent config set collection default`。

读进来的文档有 markdown、文本、rst 和 html；pdf 要额外的
`pip install 'rag-agent[pdf]'`；不认识的文件类型会报错并说出文件名，
绝不会一声不响地跳过。

## 旋钮

检索的数字值得拧，也值得记住。

```bash
rag-agent config set top_n 3          # 进上下文的有几块
rag-agent config set weights 1.0,0.8  # 稠密路与词路各占多少
rag-agent config show                  # 每个数字，以及是哪一层定的
rag-agent ask "问题是什么" --top-n 4   # 只这一次
rag-agent eval --top-n 1              # 量一量这个数字值多少
```

命令行压过设置文件，设置文件压过内置的默认。文件里写的不是数字，就**没有钉住**：
用默认值——用户的文件没有资格把检索的形状写坏。

## 消失的文档

文件不在了，就回答不了任何问题，却还在占召回的名额。所以**目录拥有它底下的文件**：
再摄取一次这个目录，消失的文件连同它们的块一起被取走。

```bash
rag-agent ingest docs/                # 文档进去了，消失的文件被取走
rag-agent ingest docs/ --keep-missing # 退路：消失的文件留下
```

单独指名的文件**永远不会被自动取走**——没人说过它所在的目录就是全部。

## 角色

代理自己不留模型清单。它向层的注册表要某个角色的模型：写着 `mode: embedding`
的条目就是嵌入的条目，写着 `mode: rerank` 的就是重排的，其余的对话。

```yaml
# ~/.rag-agent/settings.yaml
embedding: QIANWEN_TEXT_EMBEDDING
rerank: QIANWEN_TEXT_RERANKER
chat: anthropic/MiniMax-M2.5
```

用户写的文件压过注册表：注册表里一个角色有多个模型时，在那里钉死一个。
重排模型可以没有：那时代理只用向量召回，并且如实说出来。

## 密钥

代理从不读密钥。层来读：先是用户的 shell，再是 `~/.model-access/.env`，最后是
cc-switch 选中的中继。代理向层要模型，拿到的后端已经解析好了。

## 花费

层报每一次调用的钱，代理把它们加起来：嵌入、重排、写回答是三个阶段，
`answer.stages` 写着每个阶段花了多少。价格表里没有价格的模型是**未知**，
不是免费：代理写 "cost unknown"，而不是写一个零；只要有一个阶段未知，
整个回答的花费就是未知。

## 代理怎么用

```python
from rag_agent import compat, config
from rag_agent.agent import RagAgent
from rag_agent.models import Models
from rag_agent.retrieve import Retriever
from rag_agent.store import Store

roles = config.roles(compat.registry())
models = Models(roles.embedding, roles.rerank, roles.chat)

store = Store("index.db")
retriever = Retriever(store, models.embedder(), models.reranker())
answer = RagAgent(retriever, models.chatter()).ask("这是什么？")

print(answer.text)
print(answer.cost)      # 模型没有价格时是 None
print(answer.stages)    # 嵌入、重排、写作各花了多少
```

## 仓库结构

```
src/rag_agent/   # 代理
tests/rag_agent/ # 测试，用假模型
```

```bash
uv sync --locked
uv run pytest tests/rag_agent
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

测试不联网：假模型写出模型会写的东西，整个代理照常工作。

## 许可

MIT。见 `LICENSE.md`。
