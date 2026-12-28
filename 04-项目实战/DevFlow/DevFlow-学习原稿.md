# DevFlow

### 1 基础知识补充 

#### PR

- Pull Request 完整请求 
- 标题 + 描述 + 原分支和目标分支 + commit 
- 解决啥问题 加 代码修改。加review 有无要求新修改  cl是否成功 



#### CL 

- Continuous  Integration 持续集成 
- 格式检查 单元测试 类型检查 前后端构建 安全扫描  即成测试 



### 2 项目基本信息

- 多agent原因 : Issue 代码 CL 文档散落各地 没有一条完整的链路   我们的ai助手 是一个资深工程师 或者committer 自动串联issue PR CI 日志 把刀出散落的上下文拼接。分析风险 给出明确建议 
- 核心实现 : 

  - 同步 Issue。PR  CL 代码 数据库全链路。
  - RAG 智能检索。
  - 工具调用和执行 
- 核心能力 

  - 仓库健康全境 
  - Issue智能分诊
  - PR风险审查 
  - CL智能排障
  - 多Agent协同 
  - 超长对话和记忆 
  - 自动周报和沉淀 
  - 安全草稿机制 

- 架构 
  - 用户层 : 工作台 仓库  Issue页面。PR页面 CL页面 
  - 应用服务层 :  对话入口。流失返回 agent服务入口  评测和记录 
  - 智能协作:  agent主控 多agent skill
  - 知识和工具 : rag检索   会话记忆。 代码工作区  大模型借口   
  - 数据基础 :  postgreSQL 数据。API。本地仓库和知识文件  Agent 工具轨迹 

- 生态框架 
  - LangChain : 提供模型 消息 工具 agent 检索组件的通用接口  适合快速组合一套大模型应用 
  - LangGraph 负责 有状态 可循环 可分支 的Agnt编排 适合表达React plan execute 复杂流程 
  - LlamaIndex 偏向数据知识库注入。
  - Go : Eino   
    - 适合Agent服务需要较高并发或者严格资源控制
    - 团队已有微服务和基础设施 
    - 重视编译类型检查和清晰的借口约定 
    - 直接嵌入现有云原生 

  - Java : Spring ai Alibaba

- Langchain 提供模型组件 消息 和工具组件
  - 统一模型接口  
  - 统一消息结构  SystemMessage HumanMessage ToolMessage
  - 统一工具描述  StructuredTool 工具描述  bind——tools
  - 提示模板(prompt templates) 一直精确的编排ai模型的查询格式 
  - 检索模块 RAG
  - Memory 

- LangGraph 
  - 通过图来编排任务实现落地  State Node Edge Conditional Edge
  - 实现持久化 流失输出  人工介入 控制流程 

- MCP协议
  - 角色 : Host(Agent) Client Server(工具/网站/ 数据库/ 浏览器/ 文件)
  - 能力 : Server提供什么给Agent : Tools Resources  Prompt
  - 协议层: 怎么交换信息。JSON RPC  streamable HTTP


#### RAG

1. RAG应用框架。LangChain LlamaIndex 提供 Documentloader TextSplitter Retriever Reranker Prompt 组装和WorkFlower 编排 起步快。适合作原型中小型应用 
2. 搜索和知识库产品 企业知识库平台 擅长权限 关键词检索 缓和检索 
3. 托管型知识库 或者 地带吗RAG。
4. 向量检索基础设备加业务编排。milvus Qdrant 独立向量数据库。pgVector 做为PostgreSQL扩展 FAISS向量相似度搜索库。 

- 代码场景  工程缺陷 
  - embedding对于代码标识符语义理解失效 
  - RAG 管线准确率的乘法效应 
    - 文档切分 向量检索 重排序 流程复杂 
    - grep文本搜索的行为更容易解释 
  - 索引时效性代码仓库变化极快
  
- Grep 
  - 无需预先构造索引 无运维负担 
  - 额外保护数据量少 
  
- 项目落地内容
  - 当前代码和diff使用grep等直接读取 
  - 历史Issue PR 项目文档  长期记忆 使用RAG检索搜索
  - 负责人 时间 状态 直接查询数据库 或者api
  
- 切割思路 

  - 日志按照时间窗口。request ID trace ID 或者一次异常的堆栈切割 报错类型 和关键调用真  
  - 对话按照轮次切割 每次带上对话ID 时间和角色 
  - 代码需要切分 函数 类 语法块
    - 代码有语法树  作用域 倒入 调用关系和不同版本 
      - 函数签名和函数体无法切分 
      - 类方法和基名。语意不完整 

    - 流程
      - 部分文件不进入索引。(过滤应该在解析和embedding前生效 )
        - git  模块  虚拟环境 构造产物 
        - 二进制文件或者超大文件 
        - 压缩后的高噪声内容 
        - enc 和 私钥  令牌 其他敏感文件 

      - 用AST 语法树 定位代码符号 
      - 超长函数要在函数内部继续拆解  
        - 子快要重复文件路径。完整符号名 函数签名。记录相对顺序 
        - 类单独处理 可以整体入库  把类说明 字段 构造函数 作为父级上下文 按照方法建立子块

      - 解析失败必须回推 

  - chunk设定
    - embedding 模型的适配度 
    - 用户问题粒度
    - 文档结构密度 
    - 后续链路的惩戒上限
    - 工程成本和延迟

  - ![image-20261121145043851](../../配图/devflow-retrieval.png)优化流程

  - 过滤 
    - 可以在安全范围内做受控放宽结果 

  - 向量  关键词检索  合并去重。
    - BM25 :
      - 查询词确实在里面 相关度会上升 
      - 越少见的词语更容易缩小范围 
      - 系统会矫正文档长度 

  - rerank
  - 补全上下文 压缩证据 
  - Answer Gate
  - Retrieval Trave

  - 融合
    - 归一后加权
      - 能明确表达业务偏好  加入时间 来源 双路命中等奖励 
      - 同时命中 加入0.08奖励。不同检索器的原始分数会变化

    - RRF排名 Reciprocal Rank Fusion 
      - 两路分数 记录排名 不用的检索器有不同的权重没有可靠权重 的情况 只看名次 不看具体差距 

    - 去重和聚合 
      - 防止某一个文件占据完整的文档   加上 父级聚合

    - 二次排序 Rerank
      - 启发式重排: 融合分数 特征命中   来源类型  时间新鲜度 
      - cross-encoder 

  - 证据压缩。
    - 抽取压缩
      - 保留原有的代码行和句子
      - 保留异常类型和完整错误信息 
      - 保留函数签名 文件路径和行号 
      - 保留饮用需要的资源数据 

  - 回答门槛 
    - 判断是否证据足够
      - 是否有直接能回答问题的高排名证据。
      - 关键实体路径 是否匹配 
      - 关键证据是否冲突 还是支持 
      - 证据是否过期还是来自错误分支 
      - 查询是否要求了知识库中不存在的信息 

  - 检索过程记录 Trace
    - 正确证据没召回  问题在Query 切分/索引 
    - 证据召回 后 融合后掉出了TopK
    - 融合排名也够好 但是Rerank
    - 最终证据正确 但是回答错误 定位到 prompt/生成阶段 


##### 评测

- RAGAS 
  - 能否找到。是否有。回答的对不对。生成代价是否接受 
  - precision  recall  faithfulness    relevancy


#### Agent

##### tool

1. 记忆功能
   - 搜索持久记忆 对话摘要  仓库证据。
   - 读取当前对话最近原始工具。
   - 读取封存对话摘要和transcript
2. 仓库知识工具 
   - 汇总当前Issue。PR CI
   - 搜索项目历史和非结构化知识 
3. 专有 Agent
   - ·封装专用的任务输入输出和证据 
4. 工作流和安全工具 
   - 组织planner。专用agent的组合 用于合并就绪 阻塞 优先级的判断。
   - 识别可能影响外部系统的动作 

##### Memory

1. 存法 
   1. 自然语言知识 案例 文档 存储向量
   2. 明确字段 结构化数据。用户偏好  任务状态 实体属性。适合放入关系型数据库或者kv存储 
   3. 实体关系复杂可以用知识图谱 作关系约束 
2. claude code 思路 
   1. 渐进式上下文管理。 先压缩单个工具结果。然后清理。保留粒度更细的上下文 
      1. 完整转录。上下文分开存储 
      2. 压缩时间 不仅仅统计聊天文本长度   
      3. 正式摘要前治理工具结果 
         1. 限制单个工具最大结果 
         2. snip 裁剪和microcompact。压缩旧的 可以重新读取的工具结果。
      4. 压缩保存完整API轮次。 保护配对
      5. 压缩后重新注入工作状态    :  最近文件。plan状态 skill。mcp 和工具。 异步agent的状态
      6. 摘要必须提供回到原始转录的入口 保留审计记录 
      7. session memory 维护当前状态 
      8. api拒收恢复 
      9. 稳定前缀可以缓存  
3. 我们方案
   1. PostgreSQL 完整时间线。 保留所有chatmessage 支持分页 精确读取和审计
   2. 活动上下文投影   从最新的 boundary 组装摘要 复原状态 和最近信息 
   3. 请求前预算   分配空间 
   4. 单个工具压缩 和轻微compact
   5. 正式压缩和状态恢复 
   6. 反应式恢复和持续记忆 
4. 知识图谱 
   1. 流程
      1. 项目事实记忆 统一成NOde
      2. 生成Edge。按中心节点和深度选择子图
      3. 前段展示一条可追踪的项目关系链
   2. 节点Node: issue PR  code-file   document  memory  team。 session
   3. Edge :   relation source。confidence 置信度 

##### 专有agent

判断标准 

1. 输入是否完全不同  
2. 判断标准
3. 输出形式 

拆分

1. 流程业务。收集 分析 验证 交付 
2. 专业领域   适合不用标准的任务。
3. 数据来源 : 适合代码 日志 文档 分别需要不同的工具上下文。
4. 风险等级   

IssueAgent :论点分析 意图识别和结构划分诊   一次性的结构化分诊。 

PR 代码审查 plan act 和清凉的 reflection 

调用 

1. API 识别。读取仓库 
2. 组装结构化事实。
3. 根据prompt和LLMjson输出 
4. 确定性fallback约束 
5. 校验 返回 
