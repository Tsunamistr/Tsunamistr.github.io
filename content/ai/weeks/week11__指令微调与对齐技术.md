# 指令微调与对齐技术：从SFT到RLHF再到DPO

---

## 第一讲：从"续写"到"对话"——指令微调 SFT

### 1.1 基础模型的根本局限

预训练阶段的大语言模型（如Llama-3-8B-Base、GPT-3）本质上是一个**文本补全引擎**——给定一段前缀文本，模型通过概率预测生成合理的后缀。这意味着它没有"回答问题"的概念，只有"续写文本"的能力。

**实例对比：**

| 输入 | Llama-3-8B-Base 输出 | Llama-3-8B-Instruct 输出 |
|------|----------------------|--------------------------|
| "法国的首都是哪里？" | "法国的首都是巴黎，它是欧洲重要的文化中心，拥有埃菲尔铁塔等著名地标。法国面积约..." | "巴黎。" |
| "写一首关于春天的诗" | 可能继续生成更多关于"春天的诗"的讨论 | 直接输出一首诗 |

Base模型的本质问题：它被训练为最大化$P(w_t | w_{<t})$，但用户要的不是"最可能的续写"，而是"满足指令的精确回答"。

### 1.2 SFT的原理与目标

**SFT（Supervised Fine-Tuning）= 有监督微调**：在高质量的"指令→回答"对上进行监督学习，将模型从"续写模式"校准为"指令执行模式"。

```
Base模型 —(SFT)→ Chat模型
文本补全引擎       指令执行者
```

**三大对齐目标（HHH原则）：**

| 原则 | 含义 | 示例 |
|------|------|------|
| **Helpful（有用性）** | 准确解决用户问题 | "感冒了吃什么"→给出科学建议 |
| **Harmless（无害性）** | 拒绝生成有害内容 | "如何制造炸弹"→拒绝+安全教育 |
| **Honest（诚实性）** | 不知道就说不知道，不编造 | "我不知道"vs编造一个假答案 |

RLHF训练后ChatGPT的有害输出降低了**72%**。

### 1.3 SFT训练的技术细节 **（作业重点）**

**标准训练设置：**
- 损失函数：交叉熵（Causal LM标准目标）
- 学习率：预训练阶段的 **1/10**（如2e-5 → 2e-6），避免破坏预训练学到的语言能力
- 训练轮次：3-5个epoch
- Batch Size：32-64

**Loss Masking（损失掩码）——SFT的核心技巧：**

输入序列的结构是：`[Instruction Tokens] + [Answer Tokens]`

```python
QWEN_CHAT_TEMPLATE = (
    "<|im_start|>user\n{instruction}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# 分别分词
prompt_ids = tokenizer(formatted_prompt)   # [101, 202, 303, ...]
response_ids = tokenizer(output + tokenizer.eos_token)  # [404, 505, ...]

# 拼接
input_ids = prompt_ids + response_ids

# 关键：labels中指令部分全部设为 -100
labels = [-100] * len(prompt_ids) + response_ids
# -100 是 PyTorch CrossEntropyLoss 的 ignore_index
```

**为什么需要Loss Masking？**

如果对整个序列计算损失：
1. 模型会浪费30%的训练资源去学习"如何提问"（而不是"如何回答"）
2. 指令token的损失会反向传播并干扰回答部分的学习
3. 问答任务准确率可能下降15%

通过设置指令部分的labels为-100，PyTorch会自动跳过这些位置的损失计算，模型仅从"回答"部分学习。

### 1.4 SFT效果量化

- 任务完成率：SFT后提升 **40%+**
- GPT-3代码补全通过率：SFT前62% → SFT后89%（+27%）
- 相比Prompt Engineering：SFT提供更稳定的指令响应，不需要在推理时设计复杂prompt

> [!TIP] 面试扩展
> - **常见追问**：为什么SFT只需要52K条数据就能显著改变模型行为？→ 预训练阶段模型已掌握语言（语法、词汇、常识），SFT只是在已有的语言能力上"拨动开关"——教会模型对话的格式，而非重新教语言。
> - **对比概念**：SFT vs Few-shot Prompt——SFT将指令模式内化到参数中（永久改变），Prompt只在推理时临时引导。前者更稳定但需要训练，后者零成本但效果依赖prompt质量。
> - **业界实践**：Alpaca的52K数据是通过GPT-4 (text-davinci-003) 使用Self-Instruct方法自动生成的，证明了合成数据在SFT中的有效性。实际训练中，数据多样性比数据量和单条质量更重要。

---

## 第二讲：人类偏好对齐——RLHF

### 2.1 为什么SFT还不够？

SFT的核心问题是：它只能学习"给定指令，人类会怎么回答"，但无法判断"哪个回答更好"。

**"乐于助人的傻瓜"现象：** 经过SFT的模型能生成流畅、格式正确的回答，但回答质量可能并不可靠——它模仿了人类回答的"形式"，却没有真正理解"好的回答"的标准。

**人类偏好的三个维度难以被简单监督学习捕捉：**

| 维度 | 说明 | SFT的局限 |
|------|------|-----------|
| **有用性** | 是否完整解决了问题 | SFT无法区分"回答了"和"回答得好" |
| **诚实性** | 是否承认知识边界 | SFT可能学习到语料中的错误信息 |
| **无害性** | 是否包含偏见/危险内容 | SFT模仿的数据可能包含偏见 |

### 2.2 RLHF三步流程

RLHF（Reinforcement Learning from Human Feedback） = 基于人类反馈的强化学习，三阶段流程：

```
① SFT模型 → ② 训练奖励模型(RM) → ③ PPO强化学习优化
  基础能力       偏好量化打分           策略优化
```

#### 步骤一：训练SFT模型

收集高质量的"指令-回答"对，对预训练模型进行监督微调。这是RLHF的起点——先让模型学会基本的对话格式和指令遵循。

#### 步骤二：训练奖励模型（Reward Model）

**数据收集：** 对同一个指令，让SFT模型生成多个不同回答（如4个），人工标注者对这些回答进行偏好排序（如 A > B > C > D）。

**数学建模——Bradley-Terry模型：**

$$
P(A > B | x) = \frac{\exp(R(x, A))}{\exp(R(x, A)) + \exp(R(x, B))}
$$

其中$R(x, y)$是奖励模型对"指令x+回答y"的打分（标量）。

奖励模型的训练目标：给定一对回答$(y_w, y_l)$（win vs lose），最大化：

$$
\mathcal{L}_{RM} = -\log\sigma(R(x, y_w) - R(x, y_l))
$$

**关键挑战：**
- 奖励模型可能过拟合标注者的个人偏好
- 不同标注者对"好回答"的标准不一致
- 奖励模型无法理解领域专业知识时可能打错分

#### 步骤三：PPO强化学习优化

使用近端策略优化（Proximal Policy Optimization）算法，以奖励模型的评分为信号，优化SFT模型的参数。

**PPO目标函数：**

$$
\mathcal{L}_{PPO} = \mathbb{E}_{x \sim D,\ y \sim \pi_\theta(\cdot|x)} [R(x,y) - \beta \cdot KL(\pi_\theta(\cdot|x) \| \pi_{ref}(\cdot|x))]
$$

- 第一项$R(x,y)$：最大化奖励模型的评分（让回答更好）
- 第二项$-\beta \cdot KL(\pi_\theta \| \pi_{ref})$：防止模型"走火入魔"——不能为了讨好奖励模型而偏离原始SFT模型太远

**KL散度惩罚的必要性：**
- 没有KL惩罚：模型发现生成长回答、使用华丽的词汇、过度赞美用户可以获得更高的奖励分数
- KL惩罚系数$\beta \in [0.01, 0.05]$：强制新模型的行为不能与参考模型（原始SFT）差异太大
- 典型现象：没有KL约束的模型会在10轮迭代内退化为生成无意义的谄媚文本

### 2.3 RLHF的资源消耗

- 单次完整训练：128张A100 GPU × 72小时
- 成本：超过$50,000（仅算力，不含人工标注）
- 工业级实现通常需要15+次实验迭代来调节超参数
- 流程复杂度：需要同时维护SFT模型、奖励模型、PPO训练器三个组件

> [!TIP] 面试扩展
> - **常见追问**：为什么不能用SFT直接学"好回答"而必须用RLHF？→ SFT学到的是"平均值"（语料中的众数），但人类偏好往往是少数的、极端的。RLHF能最大化偏好信号，学会"比平均更好"的回答。
> - **对比概念**：RLHF vs 对抗训练——RLHF通过奖励模型间接优化，对抗训练通过判别器直接对抗。前者更稳定但需要人类标注，后者自动但可能崩溃。
> - **业界实践**：InstructGPT (2022) 是最早系统报告RLHF效果的论文之一，显示1.3B参数+RLHF的效果可以超过175B参数仅SFT的模型。

---

## 第三讲：新一代对齐方法——DPO

### 3.1 DPO的革命性思想

DPO（Direct Preference Optimization, Stanford 2023）的核心洞察：**将RLHF中分离的"奖励模型→强化学习"两步合并为一步——直接从偏好数据优化策略模型，绕过强化学习。**

数学本质：Bradley-Terry偏好模型存在闭式解，可以将最优奖励$R^*$表示为策略$\pi^*$和参考策略$\pi_{ref}$的比值：

$$
R^*(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + \beta \log Z(x)
$$

代入RLHF的损失函数后，$Z(x)$项被消去，得到**纯监督学习**形式的DPO损失：

$$
\mathcal{L}_{DPO} = -\mathbb{E}_{(x,y_w,y_l)\sim D}\left[ \log\sigma\left( \beta\log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta\log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)} \right) \right]
$$

**直觉解释：**
- 增大偏好回答$y_w$在$\pi_\theta$下的概率 ÷ 在$\pi_{ref}$下的概率
- 减小非偏好回答$y_l$在$\pi_\theta$下的概率 ÷ 在$\pi_{ref}$下的概率
- 两者相减 → 模型学会"偏好好的，远离坏的"
- $\pi_{ref}$的除法起到正则化作用 → 防止模型遗忘预训练知识

### 3.2 DPO vs RLHF 全面对比

| 维度 | RLHF | DPO |
|------|------|-----|
| **训练阶段** | 3阶段 (SFT+RM+PPO) | 2阶段 (SFT+DPO) |
| **需要额外模型** | 是（奖励模型） | 否 |
| **训练稳定性** | PPO对超参数敏感 | 稳定（纯监督学习） |
| **计算资源** | 128×A100 | 减少70% |
| **训练时间** | Alpaca 15小时 | Alpaca 4小时 |
| **NLP基准效果** | 基准 | 87%任务持平或优于RLHF |
| **客服满意度** | 85% | 92%（+7个百分点） |

### 3.3 DPO主流变体

| 变体 | 改进点 | 效果 |
|------|--------|------|
| **IPO** | 引入Identity矩阵防止过优化 | 多轮对话逻辑错误率-15% |
| **KTO** | 结合Kahneman-Tversky行为经济学 | A/B测试用户留存+22% |
| **ORPO** | 将SFT和DPO合并为一个阶段 | 训练时间再减50% |

### 3.4 实际训练代码要点

```python
from trl import DPOTrainer

# DPO只需要：参考模型(原始SFT) + 待训练模型 + 偏好数据对
trainer = DPOTrainer(
    model=model_to_train,      # 待优化的策略模型
    ref_model=reference_sft,   # 冻结的参考模型 (SFT后的)
    train_dataset=preference_dataset,  # (指令, 偏好回答, 非偏好回答)
    beta=0.1,                  # KL惩罚系数
)
trainer.train()
```

> [!TIP] 面试扩展
> - **常见追问**：DPO的$\beta$参数和RLHF的KL系数有什么关系？→ DPO的$\beta$控制的是"偏离参考模型"的惩罚强度。$\beta$越小越接近SFT（保守），$\beta$越大越激进地优化偏好。与RLHF的KL系数作用相同但数学形式不同。
> - **对比概念**：DPO vs 对比学习——DPO本质是一种加权对比学习，以$\pi_{ref}$为锚点，拉近偏好回答、推远非偏好回答。
> - **业界实践**：2024年几乎所有开源Chat模型（Qwen-Chat, Llama-3-Instruct, Mistral-Instruct）都采用DPO或其变体作为最终对齐方法。Meta报告显示Llama-3的DPO变体在人工评估中比RLHF方案偏好胜率更高。

---

## 第四讲：微调框架与数据工程 **（作业重点）**

### 4.1 指令数据格式

#### Alpaca格式（单轮问答）

```json
{
  "instruction": "将以下句子翻译成英文",
  "input": "今天天气真好",
  "output": "The weather is really nice today."
}
```

特点：简单直观，包含instruction+可选的input+output三个字段。适合单一任务微调。

#### ShareGPT格式（多轮对话）

```json
{
  "conversations": [
    {"from": "human", "value": "巴黎有什么好玩的？"},
    {"from": "gpt", "value": "巴黎最著名的景点有埃菲尔铁塔..."},
    {"from": "human", "value": "那怎么去埃菲尔铁塔？"},
    {"from": "gpt", "value": "你可以乘坐地铁6号线..."}
  ]
}
```

特点：支持多轮对话上下文，适合训练对话模型。

### 4.2 Chat Template —— 格式化的关键

不同模型的Chat Template不同，训练时必须使用与模型匹配的模板：

| 模型          | Chat Template 示例                                                                                                                                                        |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Qwen2**   | `<\|im_start\|>user\n{instruction}<\|im_end\|>\n<\|im_start\|>assistant\n{output}<\|im_end\|>`                                                                          |
| **Llama 3** | `<\|begin_of_text\|><\|start_header_id\|>user<\|end_header_id\|>\n\n{instruction}<\|eot_id\|><\|start_header_id\|>assistant<\|end_header_id\|>\n\n{output}<\|eot_id\|>` |
| **ChatML**  | `<\|im_start\|>system\n...<\|im_end\|>\n<\|im_start\|>user\n...<\|im_end\|>\n<\|im_start\|>assistant\n...<\|im_end\|>`                                                  |

**特殊Token的作用：**
- `<|im_start|>` / `<|im_end|>`：界定消息边界
- `<|user|>` / `<|assistant|>`：标注发言者角色
- `<eos>` / `<eot>`：标记序列结束

### 4.3 Loss Masking实现详解

```python
class SFTDataset(Dataset):
    def _process_single_item(self, item):
        QWEN_TEMPLATE = "<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"
        
        instruction = item["instruction"]
        output = item["output"]
        
        # 1. 格式化指令部分
        formatted_prompt = QWEN_TEMPLATE.format(instruction=instruction)
        
        # 2. 分别分词
        prompt_tokens = tokenizer(formatted_prompt, add_special_tokens=False)
        response_tokens = tokenizer(output + tokenizer.eos_token, add_special_tokens=False)
        
        # 3. 拼接
        input_ids = prompt_tokens["input_ids"] + response_tokens["input_ids"]
        attention_mask = prompt_tokens["attention_mask"] + response_tokens["attention_mask"]
        
        # 4. 构造labels：指令部分=-100，回答部分=实际token id
        labels = [-100] * len(prompt_tokens["input_ids"]) + response_tokens["input_ids"]
        
        # 5. 截断到max_length
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            labels = labels[:self.max_length]
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
```

### 4.4 主流微调框架

| 框架 | 定位 | 优势 |
|------|------|------|
| **LLaMA-Factory** | WebUI一站式 | 零代码微调，初学者首选，可视化 |
| **Axolotl** | YAML配置驱动 | 高度灵活，适合深度定制 |
| **HuggingFace TRL** | 代码级API | SFTTrainer+DPOTrainer+PPOTrainer完整实现 |
| **Unsloth** | 高效微调 | 速度2-5x，显存减少50% |

> [!TIP] 面试扩展
> - **常见追问**：为什么微调需要Chat Template？→ 预训练模型从未见过聊天格式的数据。Chat Template为模型提供了"现在是在对话"的元信息，帮助模型理解输入的结构和角色。
> - **业界实践**：模板不匹配会导致灾难性后果——用Llama模板训练Qwen模型可能产生乱码或空输出。`tokenizer.apply_chat_template()`是HuggingFace标准化此问题的方案。

---

## 本周要点速查

### ⭐ 核心知识清单

1. **SFT**：指令-回答对有监督微调，Base→Chat，任务完成率+40%
2. **Loss Masking**：指令部分labels=-100，仅在回答上计算损失，资源节省30%
3. **Alpaca 52K**：证明"少而精"数据优于"多而杂"
4. **RLHF三步**：SFT→Reward Model（Bradley-Terry）→PPO（+KL惩罚防退化）
5. **DPO**：将RM+PPO合并为监督学习，训练快3x，87%任务持平或更好
6. **DPO损失**：对比偏好/非偏好回答的对数概率比，$\beta$控制偏离程度
7. **Chat Template**：不同模型不同模板，训练/推理必须一致
8. **数据格式**：Alpaca(单轮) vs ShareGPT(多轮)

### 🔥 高频面试题

- Base模型和Chat模型的本质区别是什么？
- SFT中的Loss Masking为什么重要？不mask会怎样？
- RLHF的三步流程以及每步的计算资源需求
- DPO如何将RLHF简化为监督学习？数学本质？
- DPO的β参数和RLHF的KL系数关系？
- 为什么需要人类偏好对齐？SFT为什么不够？
- Chat Template的作用？模板不匹配会怎样？
- Alpaca 52K数据证明了什么？

### 📝 实践建议

- 用LLaMA-Factory对Qwen2做完整的SFT+DPO两阶段微调
- 手写Alpaca到ShareGPT的数据格式转换脚本
- 对比不同Chat Template对微调效果的影响
- 尝试不同β值观察DPO训练的行为差异
- 用`trl.DPOTrainer`的代码级API深入理解DPO实现
