# RAG、OCR和Embedding：LLM应用核心技术

---

## 一、RAG技术深度解析

### 1.1 RAG的核心价值

RAG（Retrieval-Augmented Generation）= 检索增强生成。四步流程替代传统两步：

```
传统LLM: 提问 → 回答（模型凭记忆回复）
RAG:     提问 → 检索 → 增强 → 生成（模型查阅资料后回复）
```

**本质变化：** LLM从依赖固有知识的"博学家"转变为具备实时资料查阅能力的"智能图书管理员"。

| 优势 | vs 微调 |
|------|---------|
| 知识更新 | 仅需更新文档库，无需重新训练 |
| 数据接入 | 支持海量外部数据源 |
| 答案溯源 | 可追溯引用来源，降低幻觉 52% |
| 成本 | 低（Embedding+向量库 vs GPU训练） |

### 1.2 RAG完整工作流

```
① 文档加载 → ② 文本切分 → ③ 向量化编码 → ④ 存入向量库
                                         ↓
⑧ 答案生成 ← ⑦ Prompt整合 ← ⑥ 相似检索 ← ⑤ 用户问题向量化
```

**各环节技术选型：**

| 环节 | 技术选择 | 关键参数 |
|------|----------|----------|
| **文档加载** | PyPDFLoader, UnstructuredLoader | 支持PDF/HTML/Word等20+格式 |
| **文本切分** | RecursiveCharacterTextSplitter | chunk_size=512, chunk_overlap=10-20% |
| **向量化** | bge-large-zh(1024维), m3e-base(768维) | 精度优先 vs 速度优先 |
| **向量库** | FAISS(本地), ChromaDB(嵌入式), Milvus(分布式) | 不同规模不同选择 |
| **检索** | 余弦相似度/点积, ANN近邻搜索 | Top-K=3-5 |

### 1.3 文本切分策略

| 策略 | 原理 | 优缺点 |
|------|------|--------|
| **字符分割** | 固定字符数切割 | 简单但可能破坏语义 |
| **递归分割** | 层级式分割，优先按段落/句子边界 | 语义感知，推荐 |
| **Markdown分割** | 保留文档结构(标题/列表) | 结构化文档最优 |
| **语义分割** | 按语义相似度变化切分 | 精度最高但慢 |

**chunk_overlap为什么重要？**
文档切分时关键信息可能正好跨在两个chunk的边界上。10-20%的重叠保留了边界处的上下文，防止"关键信息被切断"。

### 1.4 RAG优化策略 **（作业重点）**

| 优化方向 | 技术手段 | 效果 |
|----------|----------|------|
| **查询改写** | HyDE(生成假设文档→用假设文档检索) | 召回率+10-12% |
| **多路召回** | 向量检索+BM25关键词→合并→重排序 | 兼顾语义和关键词 |
| **重排序** | BERT/Cross-Encoder对Top-K二次排序 | Precision+15-20% |
| **Self-querying** | LLM自动解析查询中的元数据条件 | 结构化检索更准确 |
| **缓存机制** | 高频查询缓存结果 | 响应速度+30% |

### 1.5 调试技巧

```python
# 开启return_source_documents查看检索结果
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    return_source_documents=True  # 关键参数！
)
result = qa_chain("你的问题")
print(result["source_documents"])  # 检视检索到的原文片段
```

测试三类问题验证RAG质量：
1. **文档内相关问题** → 应准确回答
2. **文档外无关问题** → 应回答"不知道"
3. **边界模糊问题** → 考查系统的诚实性

> [!TIP] 面试扩展
> - **常见追问**：RAG和长上下文窗口模型(Long Context LLM)谁更好？→ 长上下文是把所有文档塞进Prompt(贵+慢+可能超出窗口)，RAG只检索相关片段(高效+精准)。实际中先RAG粗筛+长上下文精读是最佳组合。
> - **业界实践**：企业级RAG = 文档版本管理 + 增量索引 + 访问控制 + 审计日志。不只是搭个demo，而是完整的工程体系。

---

## 二、Embedding核心技术

### 2.1 Embedding的本质

Embedding = 将离散的非结构化数据(文字/图像)转换为**连续的、低维的数值向量**的技术。

```
"苹果" → embedding → [0.23, -0.45, 0.78, ..., 0.12]  (768维)
"手机" → embedding → [0.21, -0.43, 0.75, ..., 0.15]  (语义相近!)
"桌子" → embedding → [-0.89, 0.32, -0.11, ..., -0.67] (语义较远)
```

核心特性：语义相近的文本→向量空间中方向更接近→余弦相似度高。

### 2.2 中文Embedding模型选型

| 模型 | 维度 | 特点 | 适用 |
|------|------|------|------|
| **bge-large-zh** | 1024 | 精度最高 | 离线分析、精度优先 |
| **m3e-base** | 768 | 推理比bge快40% | 实时系统、平衡方案 |
| **text2vec-large-chinese** | 1024 | HuggingFace生态友好 | 通用场景 |

**选择原则：**
- 精度优先→bge-large（需4GB显存）
- 速度优先→m3e（仅2GB显存，延迟<50ms）
- 移动端→量化模型(<100MB)

### 2.3 向量数据库

| 方案 | 类型 | 适用规模 | 特点 |
|------|------|----------|------|
| **FAISS** | 本地库 | 百万-亿级 | Facebook开源，纯算法库 |
| **ChromaDB** | 嵌入式 | 万-百万级 | 开箱即用，Python原生 |
| **Milvus** | 分布式 | 十亿级 | 云原生，生产级 |
| **Pinecone** | 全托管 | 任意 | 零运维，按量付费 |

```
传统数据库: SELECT * WHERE value = 'exact_match'  → 精确匹配
向量数据库: SELECT * ORDER BY cosine_similarity LIMIT 5  → 相似度搜索
```

> [!TIP] 面试扩展
> - **常见追问**：为什么需要专门的向量数据库？→ 传统数据库B+树和哈希索引无法高效支持高维向量的ANN搜索。向量数据库使用HNSW/IVF等专用索引，在亿级向量中毫秒级返回Top-K。
> - **业界实践**：ANN常用算法对比——HNSW(召回高但内存大)、IVF+PQ(内存小但召回略低)、LSH(最快但召回最低)。

---

## 三、LangChain快速入门

### 3.1 设计哲学

LangChain将LLM应用的复杂流程分解为**模块化组件**，实现灵活组合与复用：

| 组件 | 作用 |
|------|------|
| **Document Loaders** | 加载PDF/HTML/Word/Notion等20+格式 |
| **Text Splitters** | 8种分割策略，递归/字符/标记/Markdown |
| **Embeddings** | 集成HuggingFace/OpenAI等300+模型 |
| **Vector Stores** | 统一接口对接Chroma/FAISS/Milvus |
| **Retrievers** | 相似度搜索/近邻查找，百万级向量/秒 |
| **Chains** | 组合检索器+LLM实现"提问→检索→生成"完整流程 |

### 3.2 构建RAG的最小可行代码

```python
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

# 1. 加载文档
loader = PyPDFLoader("knowledge.pdf")
documents = loader.load()

# 2. 切分文本
text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# 3. 向量化存储
embeddings = HuggingFaceEmbeddings(model_name="m3e-base")
vectorstore = Chroma.from_documents(chunks, embeddings)

# 4. 构建问答链
qa_chain = RetrievalQA.from_chain_type(
    llm=OpenAI(model="gpt-3.5-turbo"),
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    return_source_documents=True
)

# 5. 问答
result = qa_chain("你的问题")
print(result["result"])           # 生成的答案
print(result["source_documents"]) # 引用的原文片段
```

> [!TIP] 面试扩展
> - **常见追问**：LangChain vs LlamaIndex？→ LangChain更通用(支持各种LLM应用模式)，LlamaIndex更专注数据索引和检索。RAG任务中LlamaIndex的API更简洁，LangChain的生态更丰富。
> - **业界实践**：LangChain的链式调用在复杂场景下调试困难。2024年LangGraph(状态图)正在取代传统Chain架构，提供更好的可观察性和控制流。

---

## 四、OCR光学字符识别

### 4.1 OCR工作流程

```
光学扫描(摄像头/扫描仪) → 图像预处理(去噪/二值化/倾斜校正) 
→ 字符识别(ML模型) → 后处理(文本校正/格式整理)
```

### 4.2 RAG中的OCR应用

当知识库包含扫描件PDF(图片而非文字)时，需要OCR提取文字：

```
扫描PDF → PaddleOCR/Tesseract → 文本提取 → 同RAG正常流程
```

**六大应用场景：** 机场护照识别、名片信息提取、手写笔记转换、交通标志识别、盲人辅助、商业文档录入

> [!TIP] 面试扩展
> - **常见追问**：PDF中的文字可以直接提取还是需要OCR？→ 原生PDF(文字层)可直接PyPDFLoader加载，扫描件PDF(图片层)才需要OCR。判断方法：在PDF中尝试选中文字，选不中=扫描件=需要OCR。
> - **业界实践**：PaddleOCR是中文OCR的首选(PaddlePaddle生态)，支持80+语言，表格识别和版面分析能力强。

---

## 本周要点速查

### ⭐ 核心知识清单

1. **RAG四步**：提问→检索→增强→生成，大模型从"博学家"→"图书管理员"
2. **文本切分**：RecursiveCharacterTextSplitter, chunk_size=512, overlap=10-20%
3. **Embedding对比**：bge-large(精度) vs m3e(速度) vs text2vec(通用)
4. **向量数据库**：FAISS(本地)/ChromaDB(嵌入式)/Milvus(分布式)/Pinecone(全托管)
5. **检索优化**：查询改写(HyDE)+多路召回+重排序+缓存
6. **调试方法**：return_source_documents=True 检视检索来源
7. **LangChain组件**：Loaders+Splitters+Embeddings+VectorStores+Chains
8. **OCR应用**：扫描件→PaddleOCR提取文字→RAG流程

### 🔥 高频面试题

- RAG如何解决大模型幻觉？完整工作流程？
- 文本切分的chunk_size和overlap如何选择？
- 向量数据库和传统数据库的核心区别？
- bge-large和m3e-base选哪个？为什么？
- RAG的检索优化策略有哪些？
- LangChain的核心组件和设计哲学？
- 如何测试和调试RAG系统？

### 📝 实践建议

- 用LangChain+ChromaDB+bge构建一个本地PDF问答系统
- 对比不同chunk_size对检索精度的影响
- 实现查询改写(HyDE)提升RAG召回率
- 用PaddleOCR处理扫描件并接入RAG
