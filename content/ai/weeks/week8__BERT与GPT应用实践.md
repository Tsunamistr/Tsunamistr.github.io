# BERT与GPT应用实践

---

## 一、引言与预训练范式

### 1.1 NLP 技术演进

```
2010 规则+统计 → 2014 RNN/LSTM → 2017 Transformer → 2018 BERT/GPT → 2020+ 大模型时代
      依赖特征          序列建模              并行+长距离           预训练-微调范式
```

### 1.2 预训练-微调范式的革命

| 维度 | 传统方法 | 预训练-微调 |
|------|----------|-------------|
| **数据需求** | 海量标注数据 | 无标注数据预训练 + 少量标注微调 |
| **成本** | 高昂（标注成本） | 节省 90% 标注成本 |
| **泛化能力** | 差（任务特定） | 强（通用特征迁移） |
| **典型表现** | BiLSTM SQuAD F1 ~70% | BERT SQuAD F1 93.2% |

**两阶段训练：**
1. **预训练（Pre-training）**：在海量无标注文本上通过自监督任务学习通用语言表示
2. **微调（Fine-tuning）**：在特定任务的小规模标注数据上调整参数

> [!TIP] 面试扩展
>
> - **应用场景**：预训练-微调范式是 2018 年后 NLP 的标准做法，BERT/GPT 的出现标志着 NLP 进入"ImageNet 时刻"。
> - **常见追问**：为什么预训练只需要无标注数据？→ 自监督学习通过设计"人造标签"任务（如 MLM 中遮盖词→预测词），将无标注数据转化为监督学习问题。
> - **对比概念**：预训练-微调 vs Feature-based——前者微调整个模型，后者冻结预训练参数仅训练任务头。ELMo 是 Feature-based 的代表。
> - **业界实践**：HuggingFace Transformers 库提供 600+ 预训练模型，`model.from_pretrained()` + `Trainer` 两行代码即可完成微调。

---

## 二、Transformer 理论基础回顾

（详细内容见 Week 7，此处仅列关键点）

| 组件 | 作用 |
|------|------|
| **自注意力** | $\text{softmax}(QK^T/\sqrt{d_k})V$，所有位置一次性全局关联 |
| **多头注意力** | 8 头并行 → 不同头关注语法/指代/语义等不同特征 |
| **位置编码** | 正弦编码注入位置信息（Transformer 无内建时序） |
| **残差+LayerNorm** | 梯度高速公路，保证 6+ 层稳定训练 |
| **FFN** | $d_{model} \to 4d_{model} \to d_{model}$，两层全连接 |

> [!TIP] 面试扩展
>
> - **常见追问**：BERT 只使用 Transformer 的哪个部分？→ BERT 只用**编码器**（双向），GPT 只用**解码器**（单向自回归）。

---

## 三、BERT 深度解析 **（作业重点）**

### 3.1 架构概览

| 参数 | BERT-Base | BERT-Large |
|------|-----------|------------|
| **Transformer 层数** | 12 | 24 |
| **隐藏维度** | 768 | 1024 |
| **注意力头数** | 12 | 16 |
| **总参数量** | **1.1 亿** | 3.4 亿 |
| **训练数据** | BooksCorpus(8 亿词) + Wikipedia(25 亿词) | 同 |

### 3.2 输入表示

```
[CLS] + Token1 + Token2 + ... + [SEP] + TokenA + TokenB + ... + [SEP]
         ↑                                              ↑
     句子对分隔                                      句子对结束

最终输入 = Token Embedding + Segment Embedding + Position Embedding
```

- **\[CLS]**：聚合整个序列的表示，用于分类任务
- **\[SEP]**：分隔两个句子（用于 NSP 任务和句子对任务）
- **Segment Embedding**：区分句子 A 和句子 B

### 3.3 两大预训练任务 **（作业重点）**

**1. MLM（Masked Language Model）— 掩码语言建模**

```
输入:  "我 [MASK] 吃苹果"  →  预测: "喜欢"
```

- 随机遮盖 15% 的 token
  - 80% 替换为 `[MASK]`
  - 10% 替换为随机词（增强鲁棒性）
  - 10% 保持不变（避免"看到 \[MASK] 就知道要预测"的偏差）
- **双向上下文**：同时利用左右文信息预测遮盖词

**2. NSP（Next Sentence Prediction）— 下一句预测**

```
正例: [CLS] 我喜欢苹果 [SEP] 苹果很好吃 [SEP] → 标签 1 (连续句)
负例: [CLS] 我喜欢苹果 [SEP] 今天下雨了 [SEP] → 标签 0 (随机句)
```

- 50% 连续句子对 → 标签 IsNext
- 50% 随机句子对 → 标签 NotNext
- 学习句子级别的语义连贯性

> **注意：** 后续研究（RoBERTa）发现 NSP 在某些任务上并非必要，移除 NSP 并增大训练数据反而更好。ALBERT 用 SOP（Sentence Order Prediction）替代 NSP。

### 3.4 下游任务适配

| 任务 | BERT 适配方式 | 性能 |
|------|--------------|------|
| **文本分类** | `[CLS]` 向量 → FC → Softmax | IMDb 94.9%（比 LSTM 高 12.3%） |
| **命名实体识别** | 每个 token → FC 分类 | CoNLL-2003 F1 96.6% |
| **问答（SQuAD）** | 预测答案起止位置 | SQuAD 2.0 EM 86.9 |
| **语义相似度** | 两个 `[CLS]` 向量余弦相似度 | STS-B Pearson 90.2 |
| **文本推理（MNLI）** | `[CLS]` → 3 分类（蕴含/矛盾/中立） | 准确率 87.1 |

### 3.5 BERT 的双向性演示

```python
from transformers import BertTokenizer, BertForMaskedLM
import torch

tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
model = BertForMaskedLM.from_pretrained('bert-base-chinese')

text = "自然语言[MASK]理是人工智能的重要分支"
inputs = tokenizer(text, return_tensors='pt')

with torch.no_grad():
    outputs = model(**inputs)
    mask_idx = torch.where(inputs['input_ids'] == tokenizer.mask_token_id)[1]
    predicted_id = outputs.logits[0, mask_idx].argmax(dim=-1)
    print(tokenizer.decode(predicted_id))  # → "处" → "自然语言处理"
```

> [!TIP] 面试扩展
>
> - **应用场景**：BERT 是 NLP 理解类任务的瑞士军刀——分类、NER、QA、匹配、信息抽取，几乎所有需要"理解文本"的任务都可以用 BERT 微调解决。
> - **常见追问**：BERT 为什么不能做文本生成？→ BERT 是双向编码器，没有自回归生成机制（没有因果 mask）。虽然可以用 BERT 作为编码器+额外解码器做 conditional generation，但不是其原生能力。
> - **对比概念**：BERT vs RoBERTa——RoBERTa 移除了 NSP、增大 batch size、使用更多数据，是 BERT 的"更好的训练"版本，效果提升 2-5%。
> - **业界实践**：实际微调时 `tokenizer` 和 `model` 必须匹配（`bert-base-chinese` 配 `BertForSequenceClassification`）。不匹配的 tokenizer/model 组合会导致 token ID 映射错误。

---

## 四、GPT 深度解析 **（作业重点）**

### 4.1 架构概览

| 参数 | GPT-1 | GPT-2 | GPT-3 | GPT-4 |
|------|-------|-------|-------|-------|
| **参数量** | 1.17 亿 | 15 亿 | **1750 亿** | ~1.8 万亿（MoE） |
| **层数** | 12 | 48 | 96 | 未公开 |
| **训练数据** | BooksCorpus | WebText | Common Crawl + WebText 等 5000 亿词 | 多模态 |
| **核心能力** | 基础微调 | Zero-shot | Few-shot 学习 | 多模态、推理 |

### 4.2 预训练任务 — 自回归语言建模

```
P(w₁, w₂, ..., wₙ) = ∏ P(wᵢ | w₁, ..., wᵢ₋₁)
```

- 从左到右逐词预测，每个 token 只能看到前文（因果掩码）
- **单向性**：天生的生成能力，但缺乏双向理解
- 训练目标：最小化交叉熵损失（下一个词预测）

### 4.3 GPT 的单向性演示

```python
from transformers import GPT2Tokenizer, GPT2LMHeadModel

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained('gpt2')

text = "The weather today is"
inputs = tokenizer(text, return_tensors='pt')

with torch.no_grad():
    outputs = model(**inputs)
    next_token_logits = outputs.logits[:, -1, :]
    top3 = torch.topk(next_token_logits, 3, dim=-1)

for i in range(3):
    token_id = top3.indices[0, i].item()
    token = tokenizer.decode(token_id)
    prob = torch.softmax(next_token_logits, dim=-1)[0, token_id].item()
    print(f"{token}: {prob:.4f}")
# → "sunny: 0.1234", "beautiful: 0.0891", "a: 0.0762"
```

### 4.4 GPT 技术演进

| 阶段 | 突破 |
|------|------|
| **GPT-1** | 证明预训练+微调范式在生成任务上的有效性 |
| **GPT-2** | 15亿参数，展示 Zero-shot 能力 |
| **GPT-3** | 1750亿参数，Few-shot 能力，零样本准确率比 GPT-2 提升 42% |
| **GPT-4** | MoE 架构（激活参数仅 15%），多模态，推理效率提升 3 倍 |

> [!TIP] 面试扩展
>
> - **应用场景**：GPT 是现代生成式 AI 的代表。ChatGPT、GitHub Copilot、Claude 等产品都基于 GPT 架构或其变体。
> - **常见追问**：为什么 GPT 选择纯解码器架构？→ 解码器的因果掩码自注意力天然适合自回归生成（不能看到未来），且训练和推理行为一致。
> - **对比概念**：GPT vs ChatGPT——ChatGPT 是 GPT 的指令微调版本 + RLHF（人类反馈强化学习），在对话任务上比原始 GPT 更安全、更有帮助。
> - **业界实践**：GPT 的 "temperature" 参数控制生成多样性——T≈0 生成最确定的结果（贪婪解码，适合代码），T≈1 生成更多样化（适合创意写作）。

---

## 五、BERT vs GPT 核心对比 **（作业重点）**

### 5.1 全维度对比

| 对比维度 | BERT | GPT |
|----------|------|-----|
| **架构** | Transformer **编码器**（双向） | Transformer **解码器**（单向） |
| **注意力** | 全词自注意力（无 mask） | 因果掩码自注意力（下三角） |
| **预训练任务** | MLM + NSP | 自回归语言建模（下一词预测） |
| **上下文方向** | **双向**（同时看到左右） | **单向**（只看到左边） |
| **核心能力** | **理解**（分类、NER、QA、匹配） | **生成**（写作、对话、续写） |
| **输入处理** | `[CLS]` + 句子 A `[SEP]` + 句子 B `[SEP]` | 序列自回归（无特殊 token） |
| **输出方式** | 上下文表征向量（每个位置都有） | 下一个 token 的概率分布 |
| **参数量（Base）** | 1.1 亿 | 1.17 亿 |
| **GLUE 得分** | **87.1** | 较弱 |
| **生成连贯性** | 较弱 | **92%** |
| **SQuAD F1** | **93.2** | 较弱 |
| **训练数据** | 33 亿词 | 5000 亿词（GPT-3） |
| **时代** | "理解时代"（2018） | "生成时代"（2020+） |

### 5.2 应用场景

| 任务 | BERT | GPT |
|------|------|-----|
| 文本分类 | ★★★★★ 94.9% | ★★★☆☆ |
| 命名实体识别 | ★★★★★ 96.6% | ★★☆☆☆ |
| 问答系统 | ★★★★★ SQuAD 93.2 | ★★★☆☆ |
| 文本生成 | ★★☆☆☆ | ★★★★★ 采纳率 72% |
| 代码生成 | ★★★☆☆ | ★★★★★ Copilot 40% 自动完成 |
| 对话系统 | ★★★☆☆ | ★★★★★ |
| 语义匹配 | ★★★★★ | ★★★☆☆ |

### 5.3 联合使用模式

| 模式 | 说明 |
|------|------|
| **BERT 理解 + GPT 生成** | BERT 分析意图 → GPT 生成响应（典型聊天系统架构） |
| **GPT 生成 + BERT 校验** | GPT 生成内容 → BERT 质量评估过滤 |
| **知识增强** | BERT 提供知识 grounding → GPT 进行创意生成 |
| **多阶段流水线** | BERT 检索相关文档 → GPT 基于文档生成答案（RAG 模式） |

### 5.4 任务选择决策树

```
你的 NLP 任务是？
    ├── 理解（分类/NER/QA/匹配）→ 选 BERT（双向优势）
    └── 生成（写作/对话/翻译/代码）→ 选 GPT（自回归优势）
```

> [!TIP] 面试扩展
>
> - **常见追问**：为什么不能一个模型同时擅长理解和生成？→ T5 和 BART 尝试了这一点（Encoder-Decoder 架构），但 BERT 和 GPT 各自在专长领域仍然最优。2023 年后的 "统一模型"（如 GPT-4）通过巨大的模型容量（万亿参数）在一定程度上兼具了两者能力。
> - **对比概念**：Encoder-Decoder（T5）vs Decoder-only（GPT）vs Encoder-only（BERT）——Encoder-Decoder 适合条件生成（翻译、摘要），Decoder-only 适合开放生成，Encoder-only 适合理解。
> - **业界实践**：实际系统中常见"BERT + GPT 串联"——搜索系统用 BERT 理解 query + 检索，用 GPT 生成搜索结果摘要。微调 BERT 新增参数仅占总量 0.3%，非常高效。

---

## 六、实战 Fine-tuning **（作业重点）**

### 6.1 Fine-tuning 完整流程

```python
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer
)
from datasets import load_dataset

# 1. 加载模型和 tokenizer
model_name = "bert-base-chinese"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(
    model_name, num_labels=2
)

# 2. 数据预处理
dataset = load_dataset("your_dataset")
def preprocess(examples):
    return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512)
dataset = dataset.map(preprocess, batched=True)

# 3. 训练配置
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    num_train_epochs=3,
    warmup_steps=500,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    save_strategy="epoch",
)

# 4. 训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
)
trainer.train()
```

### 6.2 关键技术参数

| 参数 | 推荐值 | 说明 |
|------|--------|------|
| **学习率** | 2e-5 ~ 5e-5 | 太大→过拟合/震荡，太小→收敛慢 |
| **Batch Size** | 16 ~ 64 | 取决于 GPU 显存 |
| **Epochs** | 3 ~ 5 | BERT/微调通常不需太多轮次 |
| **Warmup Steps** | 总步数的 10% | 前 N 步从 0 线性增加学习率 |
| **Max Length** | 512（BERT） | 超过会被截断 |
| **Weight Decay** | 0.01 | L2 正则化，防止过拟合 |
| **Dropout** | 0.1 ~ 0.3 | 全连接层 dropout |

### 6.3 常见问题与解决

| 问题 | 表现 | 解决方案 |
|------|------|----------|
| **过拟合** | 验证集波动大 | dropout +0.2，weight decay 0.01，早停 patience=2 |
| **显存不足** | CUDA OOM | 梯度累积、梯度检查点、混合精度 FP16、减小 batch_size |
| **训练震荡** | loss 曲线大幅波动 | warmup 10% 步数 + 线性衰减，平滑度提升 40% |
| **收敛慢** | loss 下降缓慢 | 提高学习率至 3e-5，检查数据质量 |
| **部署延迟** | > 100ms/样本 | ONNX 导出（+35% 速度）、TensorRT 量化（-60% 显存） |

### 6.4 推理加速

| 方法 | 效果 |
|------|------|
| **混合精度 FP16** | 提速 60%，显存减半 |
| **ONNX 导出** | 推理速度 +35% |
| **TensorRT 量化** | 延迟降至 8ms/样本，模型缩小 75% |
| **知识蒸馏** | BERT → 小模型，推理提速 10x |

> [!TIP] 面试扩展
>
> - **应用场景**：Fine-tuning 是从业者最常用的技能——从 HuggingFace 加载预训练模型，在自有数据上微调 3-5 epochs，部署上线。
> - **常见追问**：为什么不推荐训练 BERT 从零开始？→ BERT-base 预训练需要 4-16 个 TPU 训练 4 天，成本极高。微调只需 1 个 GPU、几小时、少量标注数据。
> - **对比概念**：全参数微调 vs LoRA/Adapter——LoRA 在原始权重旁加低秩矩阵，只训练新增参数（1-3%），效果接近全微调但显存需求大减。
> - **业界实践**：`TrainingArguments` 中的 `fp16=True` 开启混合精度训练；`gradient_accumulation_steps=4` 将 batch_size 等效放大 4 倍而不增加显存。

---

## 本周要点速查

### ⭐ 核心知识点清单

1. **预训练-微调范式**：无标注预训练 → 少量标注微调，节省 90% 标注成本
2. **BERT 架构**：Transformer 编码器，双向自注意力（无 mask），1.1 亿参数
3. **MLM**：随机 mask 15% token → 双向上下文预测，学习深层语义
4. **NSP**：判断两句是否连续 → 句子级连贯性（后续 RoBERTa 移除）
5. **GPT 架构**：Transformer 解码器，因果掩码（单项），自回归生成
6. **GPT 预训练**：最大化 $\prod P(w_i | w_{<i})$，天然生成能力
7. **BERT 适合理解**：分类/NER/QA/匹配/推理，F1 普遍 90%+
8. **GPT 适合生成**：写作/对话/代码/翻译，连贯性 92%
9. **Fine-tuning 参数**：lr=2e-5, batch=32, epochs=3, warmup=10%
10. **因果掩码 vs 全注意力**：GPT 看不到未来 vs BERT 看到全部

### 🔥 高频面试题

- BERT 和 GPT 的架构核心区别是什么？
- BERT 的 MLM 和 NSP 任务分别解决什么问题？
- 为什么 BERT 能实现双向理解而 GPT 不行？
- GPT 为什么适合生成？BERT 为什么不适合生成？
- 预训练-微调范式的优势是什么？
- BERT 微调时关键超参数有哪些？
- BERT 的 `[CLS]` token 起什么作用？
- 如何选择 BERT 还是 GPT？有没有可以兼具两者能力的架构？

### 📝 实践建议

- 用 HuggingFace Transformers 加载 `bert-base-chinese` 做中文文本分类
- 用 `gpt2` 体验文本生成（temperature/p/top-k 参数的不同效果）
- 实现一个 BERT+GPT 联合系统（BERT 理解意图 → GPT 生成回复）
- Fine-tune BERT 在自己关心的领域（如医疗、法律、游戏）
- 对比 FP32 vs FP16 vs INT8 量化的推理速度和内存差异
- 学习 LoRA 微调方法（PEFT 库），在消费级 GPU 上微调大模型
