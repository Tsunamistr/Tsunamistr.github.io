# 注意力机制与 Transformer

---

## 一、发展历程与革命性意义

### 1.1 NLP 技术演进

| 年份 | 里程碑 | 突破 |
|------|--------|------|
| 2013 | Word2Vec | 分布式表示，10x 训练加速 |
| 2014 | Seq2Seq | 端到端翻译，编码器-解码器范式 |
| 2015 | Attention | 解决 Seq2Seq 信息瓶颈 |
| 2017 | **Transformer** | **完全基于注意力，RNN 被淘汰** |
| 2018 | BERT | 刷新 11 项 NLP 记录，双向预训练 |
| 2020+ | GPT 系列 | 大模型时代 |

### 1.2 Transformer 的革命性意义

| 维度 | 传统 RNN/Seq2Seq | Transformer |
|------|-------------------|-------------|
| **计算方式** | 串行（逐时间步） | 并行（所有位置同时计算） |
| **训练速度** | 慢（RNN 串行） | **快 8-12 倍** |
| **长距离依赖** | 梯度消失，>50 步衰减 | 全局关联，O(1) 距离 |
| **GPU 利用率** | < 30% | 85-92% |
| **架构** | RNN/LSTM + Attention | 纯自注意力 + 前馈网络 |

> [!TIP] 面试扩展
>
> - **应用场景**：Transformer 是 2017 年后所有大模型的基础架构——BERT/GPT/T5/Llama/Claude 全部基于它。
> - **常见追问**：为什么 Transformer 能实现并行计算？→ RNN 的 $h_t$ 依赖 $h_{t-1}$（串行瓶颈），Transformer 的自注意力通过矩阵乘法一次性计算所有位置间的相似度，矩阵乘法天然可并行。
> - **对比概念**：Transformer vs RNN——复杂度上能并行 vs 必须串行，结构上 QKV 全局关联 vs 隐藏状态逐步传递。
> - **业界实践**：2017 年被 NIPS 收录的论文 "Attention Is All You Need" 有超过 10 万次引用，是整个深度学习史上最高引的论文之一。

---

## 二、传统 Seq2Seq 模型的局限

### 2.1 Seq2Seq 架构回顾

```
编码器（LSTM）→ 固定维度上下文向量 C = h_T → 解码器（LSTM）→ 输出
```

| 问题 | 表现 | 数据 |
|------|------|------|
| **信息压缩瓶颈** | >100 词序列信息保留率仅 23% | 早期输入在解码后期衰减 60%+ |
| **长距离依赖弱** | >50 词修饰关系识别率 31% | 梯度消失 |
| **重复生成** | 翻译中 47% 的重复错误 | 解码器过度依赖已生成文本 |
| **无法并行** | 串行计算，训练速度慢 8-12x | GPU 利用率 < 30% |

### 2.2 信息瓶颈问题的本质

静态上下文向量 $C = h_T$ 是整个输入序列的唯一表示——无论输入多长，解码器只能从这一个向量中读取所有信息，这就像**通过一个像素点来看一整幅画**。

> [!TIP] 面试扩展
>
> - **应用场景**：Seq2Seq 已基本被 Transformer 取代，但编码器-解码器范式（结构概念）仍然存活。
> - **常见追问**：Seq2Seq + Attention 与纯 Transformer 的区别？→ Seq2Seq+Attention 仍以 RNN 为核心（串行），Attention 只是"增强"。Transformer 以 Attention 为唯一信息交换方式（并行）。
> - **对比概念**：Teacher Forcing vs Scheduled Sampling——前者训练时用真实目标词而非模型预测词，虽加速收敛但导致曝光偏差（exposure bias）。
> - **业界实践**：虽然 Seq2Seq 不再用于 NLP，但它在时间序列预测（如 DeepAR）、语音合成（Tacotron）等领域仍有应用。

---

## 三、注意力机制核心原理 **（作业重点）**

### 3.1 核心思想

注意力机制模拟人类的**选择性关注**能力——面对大量信息，只聚焦于与当前任务最相关的部分。

```
传统 Seq2Seq：编码器 → C（固定向量）→ 解码器（所有位置平等访问 C）
带 Attention：编码器 → h_1, h_2, ..., h_T → 解码器（动态加权访问各个 h_i）
```

| 优势 | 说明 |
|------|------|
| **动态聚焦** | 每个解码步骤可以选择关注输入的不同位置 |
| **信息保留** | 200 词文本中句首保留率从 23% → 85% |
| **可解释性** | 注意力权重可视化 → 理解模型"看到"了什么 |
| **并行处理** | 摒弃串行，所有位置同时计算注意力 |

### 3.2 QKV 注意力模型 **（作业重点）**

**三元组定义：**

| 角色 | 含义 | 类比 |
|------|------|------|
| **Q（Query）** | 当前要查询的信息需求 | 你在搜索引擎中输入的搜索词 |
| **K（Key）** | 所有位置的内容索引/标签 | 数据库中所有文档的标题 |
| **V（Value）** | 实际用于聚合的内容 | 数据库中每个文档的正文 |

**直观理解：** 用 Query 去匹配所有的 Key（计算相似度），按相似度加权聚合对应的 Value。

### 3.3 缩放点积注意力 **（作业重点）**

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

**五步计算流程：**

```
① 线性投影: Q = W_Q·x, K = W_K·x, V = W_V·x    (d_model → d_k)
② 相似度计算: scores = Q·K^T / √d_k             (点积 + 缩放)
③ Mask: mask==0 的位置 scores = -1e9             (遮蔽不可见位置)
④ 权重归一化: attention_weights = softmax(scores)  (行方向, 和为1)
⑤ 加权聚合: output = attention_weights · V         (按权重混合)
```

**为什么要除以 $\sqrt{d_k}$？**

当 $d_k$ 很大时，点积 $QK^T$ 的方差 ≈ $d_k$，值域过大 → Softmax 落入饱和区（梯度接近 0）→ 除以 $\sqrt{d_k}$ 将方差控制在 1.0 附近。

```python
import torch
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, d_k, mask=None):
    # Q, K, V: (batch, seq_len, d_k)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)  # 遮蔽位置 → softmax≈0
    
    attention_weights = F.softmax(scores, dim=-1)      # 行方向归一化
    output = torch.matmul(attention_weights, V)          # 加权聚合
    
    return output, attention_weights
```

> [!TIP] 面试扩展
>
> - **应用场景**：QKV 注意力是 Transformer、BERT、GPT 等所有大模型的基石。
> - **常见追问**：为什么叫 QKV 而不是直接用输入 x？→ 通过 $W_Q, W_K, W_V$ 三个可学习投影，模型可以灵活学习"什么该被关注"（Q）、"有什么特征可被关注"（K）、"关注到后该提取什么信息"（V）。
> - **对比概念**：Softmax 温度系数——temperature T < 1 使分布更尖锐（更确定），T > 1 使分布更平坦（更随机），用于控制生成多样性。
> - **业界实践**：FlashAttention（2022）通过 IO-aware 算法将注意力计算的内存访问次数减少 10x，是当前最快的注意力实现，已被 PyTorch 2.0 集成。

---

## 四、Transformer 架构详解 **（作业重点）**

### 4.1 整体架构

```
                    Transformer
        ┌─────────────────────────────┐
        │        编码器 (×6)          │
        │  ┌───────────────────────┐  │
        │  │ Multi-Head Self-Attn  │  │
        │  │   + Add & Norm        │  │
        │  │ Feed Forward          │  │
        │  │   + Add & Norm        │  │
        │  └───────────────────────┘  │
        ├─────────────────────────────┤
        │        解码器 (×6)          │
        │  ┌───────────────────────┐  │
        │  │ Masked Multi-Head Attn│  │
        │  │   + Add & Norm        │  │
        │  │ Cross-Attention       │  │
        │  │   + Add & Norm        │  │
        │  │ Feed Forward          │  │
        │  │   + Add & Norm        │  │
        │  └───────────────────────┘  │
        └─────────────────────────────┘
```

### 4.2 编码器 (Encoder)

- 6 个相同层堆叠，每层 2 个子层
- **多头自注意力**：所有位置间互相计算注意力
- **前馈网络**：两层全连接（$d_{model} \to d_{ff} \to d_{model}$），$d_{ff} = 4 \times d_{model}$
- **残差连接 + 层归一化**：Add & Norm，保证梯度流动

### 4.3 解码器 (Decoder)

- 6 个相同层堆叠，每层 3 个子层
- **掩码自注意力**：防止看到未来位置（因果掩码 triangle mask）
- **交叉注意力**：Q 来自解码器，K/V 来自编码器输出
- **前馈网络**：与编码器相同

### 4.4 输入处理

```
输入文本 → Token 嵌入 + 位置编码 → 编码器输入
```

| 组件 | 作用 | 维度 |
|------|------|------|
| **Token 嵌入** | 词 ID → 稠密向量 | [seq_len, d_model] |
| **位置编码** | 注入位置信息 | [seq_len, d_model] |
| **最终输入** | 嵌入 + 位置编码 | [seq_len, d_model] |

---

## 五、关键技术实现 **（作业重点）**

### 5.1 多头注意力（Multi-Head Attention）

将 $d_{model}$ 维度拆分为 h 个头（如 8 头），每个头在低维子空间独立计算注意力，然后拼接。

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
    
    def split_heads(self, x):
        # [batch, seq, d_model] → [batch, heads, seq, d_k]
        batch, seq, _ = x.size()
        return x.view(batch, seq, self.num_heads, self.d_k).transpose(1, 2)
    
    def combine_heads(self, x):
        # [batch, heads, seq, d_k] → [batch, seq, d_model]
        batch, _, seq, _ = x.size()
        return x.transpose(1, 2).contiguous().view(batch, seq, self.d_model)
    
    def forward(self, x, mask=None):
        # 五步流程
        Q = self.W_q(x)                       # ① 线性变换
        K = self.W_k(x)
        V = self.W_v(x)
        
        Q = self.split_heads(Q)               # ② 分头
        K = self.split_heads(K)
        V = self.split_heads(V)
        
        attn_out, weights = self.scaled_dot_product_attention(Q, K, V, mask)  # ③ 注意力
        
        attn_out = self.combine_heads(attn_out)  # ④ 合并头
        
        return self.W_o(attn_out), weights       # ⑤ 输出投影
```

**为什么需要多头？**

不同头自动学习不同关注模式：
- 头 1：位置关注（相邻词）
- 头 2：词性关注（名词-动词）
- 头 3：句法关注（主谓宾关系）
- 头 4：语义关注（同义/反义）

**头数选择：** 8 头在大多数任务中最佳。头数超过 12 导致单头容量不足。

### 5.2 位置编码 **（作业重点）**

Transformer 没有 RNN 的时序记忆，需要显式注入位置信息。

**正弦位置编码：**

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

```python
import torch
import math

def sinusoidal_positional_encoding(seq_len, d_model, device='cpu'):
    pe = torch.zeros(seq_len, d_model, device=device)
    position = torch.arange(0, seq_len, dtype=torch.float, device=device).unsqueeze(1)
    
    # div_term = 1 / 10000^(2i/d_model)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float, device=device) 
        * (-math.log(10000.0) / d_model)
    )
    
    pe[:, 0::2] = torch.sin(position * div_term)   # 偶数位：sin
    pe[:, 1::2] = torch.cos(position * div_term)   # 奇数位：cos
    
    return pe
```

| 对比维度 | 正弦编码 | 可学习编码 |
|----------|----------|------------|
| **参数** | 0（确定性函数） | d_model × seq_len |
| **外推能力** | 可处理训练未见的长度 | 限定于训练最大长度 |
| **泛化能力** | 强（相对位置天然编码） | 弱 |
| **精度** | 略低 | 略高（有数据时） |

### 5.3 残差连接 + 层归一化

每个子层后：`output = LayerNorm(x + Sublayer(x))`

- **残差连接**：梯度"高速公路"，缓解深层网络的梯度消失
- **层归一化**：沿特征维度标准化，稳定训练，加速收敛

> [!TIP] 面试扩展
>
> - **应用场景**：多头注意力 + 位置编码 + 残差连接 = Transformer 的三大基石。
> - **常见追问**：为什么正弦编码可以外推？→ 正弦函数是连续周期的，任意位置 pos 都有定义，不像可学习编码的参数量局限于训练时的最大长度。
> - **对比概念**：LayerNorm vs BatchNorm——LN 沿特征维度归一化（适合 NLP 变长序列），BN 沿 batch 维度归一化（适合 CV 固定尺寸）。
> - **业界实践**：现代 Transformer 变体（如 Llama、GPT-4）使用 RoPE（旋转位置编码），相比正弦编码能更好地建模相对位置。

---

## 六、注意力机制变体与 Transformer 演进

### 6.1 注意力变体

| 变体 | 核心方法 | 复杂度 | 适用场景 |
|------|----------|--------|----------|
| **稀疏注意力** | 仅计算局部窗口 | $O(n\sqrt{n})$ | 2048 词长文本，速度提升 4.2x |
| **线性注意力** | 核函数近似 Softmax | $O(n)$ | 移动端部署，内存减少 60% |
| **低秩近似** | 矩阵分解降秩 | — | 参数减少 35%，性能仅降 2% |
| **相对位置** | 相对位置替代绝对位置 | — | 泛化 +15%，未见过长度更稳定 |

### 6.2 Transformer 变体

| 变体 | 特点 | 应用 |
|------|------|------|
| **Reformer** | LSH 注意力，处理 64K 词 | 长文档分析 |
| **ViT** | 图像切分为 patch → Transformer | 图像分类 87.1%（超 CNN 3.2%） |
| **CLIP** | 图文联合训练 | 零样本分类 76.2% |
| **混合专家（MoE）** | 稀疏激活，万亿参数 | GPT-4、Mixtral |

> [!TIP] 面试扩展
>
> - **应用场景**：Transformer 的应用已远超 NLP——ViT（视觉）、Wav2Vec（语音）、AlphaFold（蛋白质）、Decision Transformer（强化学习）。
> - **常见追问**：为什么稀疏注意力不会丢失关键信息？→ 大多数注意力权重集中在稀疏的少数位置（长尾分布），丢弃尾部权重影响极小。GPU 上矩阵乘法受限于 IO 而非计算，减少读写量反而加速。
> - **对比概念**：Reformer vs Longformer——两者都使用稀疏注意力，但 Reformer 用 LSH（局部敏感哈希），Longformer 用滑动窗口+全局注意力（更灵活）。
> - **业界实践**：GPT-4 使用了 MoE（混合专家），Mixtral 8×7B 证明 8 个专家的 MoE 模型（推理时只激活 2 个）可以达到更大密集模型的效果。

---

## 本周要点速查

### ⭐ 核心知识点清单

1. **注意力核心公式**：$\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
2. **QKV 含义**：Query（查询需求）、Key（索引标签）、Value（实际内容）
3. **缩放因子 $\sqrt{d_k}$**：防止点积方差过大 → Softmax 饱和 → 梯度消失
4. **Mask 机制**：mask==0 的位置设 -1e9 → Softmax ≈ 0 → 该位置不被关注
5. **多头注意力**：分头 → 独立计算 → 拼接 → 输出投影，不同头关注不同模式
6. **正弦位置编码**：$\sin$ 偶数位，$\cos$ 奇数位，无需学习，可外推
7. **残差 + LayerNorm**：每个子层后 Add & Norm，梯度高速公路
8. **编码器**：6 层 × (多头自注意力 + FFN)，无 mask
9. **解码器**：6 层 × (掩码自注意力 + 交叉注意力 + FFN)，有因果 mask
10. **前馈网络**：两层 FC，$d_{ff} = 4 \times d_{model}$
11. **掩码自注意力**：下三角 mask，防止解码器"偷看"未来位置

### 🔥 高频面试题

- 请推导缩放点积注意力的完整公式，并解释为什么除以 $\sqrt{d_k}$？
- Q、K、V 分别是什么？为什么需要三个不同的投影？
- 多头注意力的原理？不同头在关注什么？
- 为什么需要位置编码？正弦编码和可学习编码的优劣？
- Transformer 的编码器和解码器有什么区别？
- LayerNorm 和 BatchNorm 的区别？为什么 Transformer 用 LayerNorm？
- Transformer 相比 RNN/LSTM 的核心优势是什么？
- Self-Attention 的时间复杂度是多少？如何优化？

### 📝 实践建议

- 用 PyTorch 从零实现缩放点积注意力 + 正弦位置编码 + 多头注意力
- 画出 QK 注意力热力图，观察不同头的关注模式
- 用 HuggingFace Transformers 加载 BERT/GPT 进行情感分析
- 对比 RNN/LSTM/GRU/Transformer 在同一分类任务的训练速度和准确率
- 实现因果掩码（下三角 mask），理解解码器自注意力
