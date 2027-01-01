# rag-agent

一个会读文档、会回答问题的代理。

它站在模型层 [`model-access`](https://github.com/sds819/model-access) 之上，
但它不做层做的事：它不找密钥，不认厂商，不直接调厂商。它向层要**某个角色的
模型**——一个嵌入的、一个重排的、一个对话的——然后读文档。

```bash
pip install rag-agent-lite
```

发行包叫 `rag-agent-lite`，导入名是 `rag_agent`。

## 部署

代理能回答之前，要有三样东西在位：**包**、**层的注册表**（各个角色的模型）、
**层的密钥**。

### 1. 包

它是一个普通的 Python 发行包。conda 环境是它合适的家：

```bash
conda create -n rag-agent python=3.11     # 建一次
conda activate rag-agent
cd /path/to/rag-agent
pip install -e .                            # 代理，以及它脚下的层
pip install pytest ruff mypy pytest-cov    # 干活的家伙：pip 不读
                                            # [dependency-groups]
```

`pip install -e .` 把 `rag-agent` 放进环境的 PATH。先看一眼：

```bash
rag-agent --help
pytest tests/rag_agent -q                   # 测试不联网
```

用 `uv` 的话，同样这几步是 `uv sync --locked` 与 `uv run pytest
tests/rag_agent`：uv 读项目的依赖组，pip 不读。

### 2. 层的注册表

代理向层要某个角色的模型，所以层要有说得清自己做什么的条目。注册表在
`~/.model-access/settings.yaml`：

```yaml
models:
  chat:
    model_name: anthropic/MiniMax-M2.7
    api_base: https://api.nengpa.com/anthropic
    mode: chat
  embed:
    model_name: qwen3.7-text-embedding-flash
    api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
    mode: embedding
  rerank:
    model_name: qwen3.7-text-rerank
    api_base: https://dashscope.aliyuncs.com/compatible-mode/v1
    mode: rerank
```

**那个文件里没有密钥。** 密钥由层自己找：先是用户的 shell，再是
`~/.model-access/.env`，最后是 cc-switch 选中的中继。千问的密钥写进层的那
个文件，同一个密钥有两个名字：

```bash
# ~/.model-access/.env
OPENAI_API_KEY=sk-...
DASHSCOPE_API_KEY=sk-...
```

嵌入是用 OpenAI 协议问的，重排走的是厂商自己的那个面，所以这两个名字都要有。

条目的 mode 就是它的角色：`mode: embedding`、`mode: rerank`、`mode: vision`，
其余的对话。没有 mode 的条目就是对话的。

`vision` 这个角色层不认识：层只认三个 mode，其余的读的时候会被丢掉，所以代理
再读一次层的那份文件，**只为了这一个字段**。写着 `mode: vision` 的条目就是
**能看图的模型**——代理把图放进消息里问它，它说的话就是文档里的词。

代理自己的文件 `~/.rag-agent/settings.yaml`，在注册表里一个角色有多个条目时
把角色钉死：

```yaml
embedding: embed
rerank: rerank
chat: chat
vision: vision
```

看一眼代理看见了什么：

```bash
rag-agent models        # 每个角色、它用的条目、价格（或者"未知"）
```

### 3. 嵌入面

写索引需要一个嵌入的模型——向量不是可选项。上面的条目指着千问那个说
OpenAI 协议的面，层就在那儿跟它说话。

网络不在的时候，本机的一个面是退路：本地的一个面提供同一个面，层用
OpenAI 协议跟它说话：

```bash
ollama serve &
ollama pull nomic-embed-text
```

```yaml
  local:
    model_name: openai/nomic-embed-text
    api_base: http://127.0.0.1:11434/v1
    api_key: ollama
    mode: embedding
```

那个面在 `http://127.0.0.1:11434/v1`，注册表的条目指着它。
**`ingest` 之前那个面必须起着。**

重排的模型可以没有：那时代理只用向量召回，并且在回答里如实说出来。

### 4. 跑起来

```bash
rag-agent ingest eval/corpus                          # 把文档读进索引
rag-agent ask "what is the schema version?"           # 提问
rag-agent --lang zh ask "存储的 schema 版本是几？"    # 同一个命令，说中文
rag-agent web --port 8787                             # 页面，只绑 127.0.0.1
```

索引在 `~/.rag-agent/index.db`，除非 `--db` 说了别的。

两个模型的向量不可比，所以换了嵌入模型就是换了一个集合：旧的不会被覆盖，
新的建在旧的旁边，用一个设置说现在用哪一个。见 [blue-green](#blue-green)。

```bash
rag-agent ingest eval/corpus --collection qwen --embedding embed
rag-agent config set collection qwen                  # 退路：config set collection default
```

两件事是正常的，不是错：litellm 价格表里没有的模型会打一行
`Could not calculate cost for model ...`，代理把花费报成**未知**
（房规：空字段不是值）；缺重排模型这件事会在回答里说出来。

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
- **让用户选模型**：页面上摆着模型层注册表里的对话、重排、嵌入三个模型，
  选完写进设置文件——命令行读的是同一份
- **页面是玻璃的**：一层极光在后面，面板在上面模糊，跟随系统的明暗
- **页面分三栏**：左边是历史记录，中间是对话窗口，右边是模型配置；
  过去的每一轮都能点开重读，连同它当时说的话
- **说清每块资料的来路**：文档的地址、重排模型给的关联性、两条路合起来
  握住多少的置信度——没有的分数就不显示，绝不拿 0 顶替
- **页面有自己的尺寸**：宽 80%、高满屏，而屏幕**不滚**——每一栏自己滚
- **有一页文档**：选文件、贴文本、写本机路径——左边是原文，右边是切好的块；
  只有一个按钮把它写进索引，也只有这一个按钮要花钱
- **只摆读得动的文档**：页面的选择器被告知代理读得动的那些种类（md、txt、pdf、
  doc、xls、ppt 等等），清单就写在选择器下面——代理的边界是看得见的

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
rag-agent reading                # 量文档读出来是什么样：离线、免费
rag-agent reading --check        # 那道门：读出来的要像文档本来的样子
rag-agent config set judge NAME  # 钉死裁判用的模型
rag-agent web                   # 提问的页面，127.0.0.1:8787
rag-agent migrate --from old.db # 把旧形状的索引搬进新的索引
rag-agent collections          # 索引里的各个集合，以及各自由什么模型做成
```

`python -m rag_agent` 是同一个命令。`--lang zh` 说中文。
`--collection NAME` 指明集合：集合绑定在做出那些向量的模型上，
两个模型的向量永远不放在同一张表里。

## 页面

代理有一个自己的页面：一个问题，一个回答，和回答背后的那些块。

```bash
rag-agent web                   # http://127.0.0.1:8787 —— 默认的端口
rag-agent --lang zh web         # 同一个页面，说中文
rag-agent web --port 9000       # 换一个端口
rag-agent web --db other.db     # 换一个索引
rag-agent web --collection blue # 换一个集合
```

默认的端口是 **8787**，命令的 help 里写着它。默认端口上已经有本代理的页面在跑
的时候，命令说它在哪儿，然后正常退出——用户要的就是那个页面，而页面已经在那儿：

```bash
$ rag-agent web
the page is already at http://127.0.0.1:8787
```

端口被别的东西占着的时候，代理给的是自己的一句话和退出码 7，不是别人那库的一摞栈：

```bash
$ rag-agent web
端口 8787 已经被占住了：那儿已经有一个在听着（关掉它，或者用 --port 换一个）
```

**一个端口，两种语言。** 页面的语言是**这一次请求**的语言，不是进程的语言：
地址在中国的读者看到中文页，别处的读者看到英文页，页头还有一个按钮写着另一种
语言——读者自己按的那个，浏览器记着，**比地址说了算**。

```bash
rag-agent web --host 0.0.0.0        # 页面对世界开放：谁进来都能提问
```

访客的地址不出这台机器：中国的地址段房里有（注册表的分配表，取自哪天写在文件
里），而本机的地址——以及 IPv6 的地址（注册表不按国家给 IPv6）——是**不知道**，
不是「不是中国」：这时页面说启动时的那种语言，**而页面默认是中文**（房对自己
的人说中文），**`--lang` 可以改**。

对世界开放的页面，谁进来都能提问：花的是模型的钱，页面上还站着用户的文档名
与对话。启动的时候命令会说一句。

页面有两种停法，两种都说着同一句话：在跑命令的那个终端里按键盘，或者从
shell 发一个信号。

```bash
$ rag-agent web
页面在 http://127.0.0.1:8787
^C
页面停了
```

```bash
$ kill $(lsof -ti tcp:8787)     # 那句话在页面的那个终端里说
```

页面由标准库伺服：代理不带 web 框架。

页面上写着：

- **回答**，每条结论后面是它依据的块名；
- **每个名字的核对**：指着库里一块资料的名字会说清楚，指着不存在的名字会被标出来；
- **降级说明**：「块只按融合排序：注册表里没有重排模型」这类话是**说出来的**，不是藏起来的；
- **走过的路与账**：路线（单趟／代理环／弃答）、token、耗时、花费——
  模型没有价格时，花费是**未知**；
- **索引里的文档**，以及每篇有多少块；
- **上一问**，让人看得见这个答案是问什么的。

它拒绝什么，怎么拒：

| 面 | 做法 |
| --- | --- |
| 地址 | 服务只绑 `127.0.0.1`；`Host` 不是本机就 403 |
| 别的站 | 表单带一个 token；没有它的请求 403 |
| 文件 | 超过 1 MB 的请求体 413，而且先读干净再回——客户端才分得清拒绝与失败 |
| 人群 | 最多同时答四个问题，其余的说「忙」：模型是共享的东西，同时十个问题就是十倍的钱 |
| 内容 | 页面上的一切都转义过；文档的文字不执行、不渲染 |
| 索引 | 一次请求开一次索引，用完即关 |
| 密钥 | 页面永远不显示密钥 |

页面自己不留状态：每一个问题都是照那一刻磁盘上的索引问的。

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

读进来的文档有 markdown、文本、rst、html、csv，还有 office 的文档（word、
excel、ppt）；pdf 要额外的 `pip install 'rag-agent-lite[pdf]'`，office 要额外的
`pip install 'rag-agent-lite[office]'`，扫描件要额外的
`pip install 'rag-agent-lite[scan]'`（把页面画成图）和机器上的 OCR 程序
`tesseract`（跟 LibreOffice 一样，是程序而不是依赖）；不认识的文件类型会报错并
说出文件名，绝不会一声不响地跳过。

office 的老格式（`.doc`、`.ppt`）由 LibreOffice 来读：代理找到它，请它写成新格式，
自己读结果。读不进来的文件不会把整个文件夹带走——它在最后被点名，并说清原因。

pdf 是按**版面**读的：字站在页面上说它站的位置，代理据此把行放回段落——缩进的
行是段落的开头，字号更大的是标题，被页断开的一段话在下一页接上。所以 pdf 切出来
的块从段落的头开始，并且带着它那一章的标题。

图里没有词，代理读不出图里有什么，但它说得出**这里有一张图**，而且说在图站的
地方：pdf 是 `[image (page 12)]`，office 的文档是 `[image]` 和 `[chart]`。图表上
的数字是标签，不是段落——它们不会变成一块一块只有"120"的资料。

每一页先判一次再走一条路：**扫描件**（几乎没有词，而且图盖住了整页）归 OCR 程序，
词页里的**图**归注册表里的 `vision` 角色。

扫描件是读得出来的：页面先被画成图（extra `rag-agent-lite[scan]` 带来栅格化器），
机器上的 OCR 程序 `tesseract` 读这张图，说出每个词站在哪里——于是扫描件的词走的是
和词页一样的读法，段落和标题照样出来。

机器上的程序可以是别的。代理向程序要一页的字，它听得懂两种口音：`tesseract` 的
口音（一页的字来的是一张 TSV）和 `paddleocr` 的口音（一页的行来的是一份 JSON）。
`paddleocr` 不是代理的依赖——它是机器上的程序，跟 `tesseract` 一样——所以用户自己
装、自己钉，扫描件就由它读：

```bash
rag-agent config set ocr_program /path/to/paddleocr
```

Paddle 读中文页读得更准（干净的一页：0.999 对 0.976，真话是那一页自己的文字层），
也慢得多（一页 8 秒对 1.1 秒），所以机器上的程序还是 `tesseract`，Paddle 站在门口，
给愿意为中文扫描件多等一会儿的人。

pdf 里的**大图**也是读得出来的：图从页面里取出来，交给能看图的模型，它说的话
就是文档里的一块——`[image (page 12)]: 一张柱状图……`——所以图里的字能被搜到。
模型是看图猜出来的，所以文档会说**这一页是看图的模型读出来的**。读不动的图
（没有看图的模型、模型没回答、图取不出来、图太小）会说：**哪几页是图，读它要靠
哪个工具**——不说就等于悄悄丢了几页。

office 的**图**走同一条路：图从文件里取出来（office 的文档是一个 zip，图是里面的
另一份文件），交给能看图的模型，它说的话也是文档里的一块——`[image]: 一张柱状图
……`。老的 `.doc` 和 `.ppt` 先由 office 转成新的，然后它们的图照样读出来。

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

## 发一版

一个版本是从一个 tag 上 PyPI 的。tag 说是哪个版本，代码也得说同一个——
两者不一样，这趟就在构建之前停住：不是代码里那个版本，就是没人要的那个版本。

```bash
# 1. 代码里的版本：src/rag_agent/version.py
#    VERSION = "0.6.5"
# 2. tag
git tag v0.6.5 && git push origin v0.6.5
# 3. 在 GitHub 上用那个 tag 发一个 Release：workflow 就跑起来了
```

workflow 是 `.github/workflows/release.yml`：它构建 sdist 和 wheel，用 twine
检查一遍，然后发出去。它**不需要密钥**：PyPI 按 workflow 的名字和仓库认它，
自己发一个只活几分钟的令牌。

publisher 要登记一次，在项目的页面上：
<https://pypi.org/project/rag-agent-lite/settings/publishing/> —— 那一页上的
四个字段必须正好是这样：

| 字段 | 填什么 |
| --- | --- |
| 项目 | `rag-agent-lite`（你所在的那一页） |
| owner | `sds819`——GitHub 上仓库的**主人**，不是 PyPI 账号的名字 |
| 仓库名 | `rag-agent` |
| workflow | `release.yml`——workflow 的**文件名**，别的都不算 |
| environment | 留空：workflow 没有 environment |

workflow 只认自己文件的名字：登记的东西只要有一个字不一样——填了 workflow
的显示名、填了 PyPI 账号的名字、仓库名里带上了主人——这个 publisher 就不存在，
发布会以 `invalid-publisher` 停住。登记没登记对之前，workflow 跑到发布那一步
就停住。

已经在 PyPI 上的那几个版本**没有自己的 tag**：发出去的文件取不回来，PyPI 也不收
同一个名字的第二个文件。**来源提交就是记录**，`CHANGELOG.md` 写着这八个版本各
自是从哪个提交来的。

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
