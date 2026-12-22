# 错误码

错误码是稳定的一串字符，脚本靠它判断。

## 存储

- E_STORE_404：集合里没有这个文档。
- E_STORE_409：集合已经绑定在另一个嵌入模型上，不能换。
- E_STORE_423：索引文件被另一个进程锁着。
- E_STORE_512：向量的维度与集合的 dims 不一致。

## 检索

- E_SEARCH_EMPTY：召回为空，问题应当弃答。
- E_SEARCH_TIMEOUT：检索超过时限。

## 层

- E_LAYER_NO_MODEL：注册表里没有这个角色的模型。
- E_LAYER_TIMEOUT：模型没有在时限内回答。

## 代理

- E_AGENT_ABSTAIN：资料库里没有能回答这个问题的内容。
- E_AGENT_NO_CITATION：回答里没有一条引用。
- E_AGENT_INVALID_CITATION：引用指向了一块并不存在的资料。
