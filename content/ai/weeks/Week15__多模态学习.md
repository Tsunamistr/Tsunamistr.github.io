# 多模态AI实战：跨越感官的智能

---

## 一、多模态学习概述

### 1.1 为什么需要多模态

世界的本质是多模态的——人类认知依赖视觉、语言、听觉等多种感官输入的融合。单模态AI(如纯文本LLM)只能理解"文字描述的世界"，多模态AI才能真正"看到、听到、理解"世界。

### 1.2 典型应用场景

| 任务 | 输入 | 输出 | 核心能力 |
|------|------|------|----------|
| **视觉问答(VQA)** | 图片+问题 | 自然语言回答 | 跨模态理解 |
| **图像描述生成** | 图片 | 文字描述 | 视觉→语言转换 |
| **图文检索** | 文本/图片 | 匹配的图片/文本 | 跨模态语义对齐 |
| **零样本分类** | 图片+类别文本 | 分类结果 | 开放域识别 |

---

## 二、CLIP模型深度剖析 **（作业重点）**

### 2.1 CLIP的革命性思想

传统图像分类：人工标注ImageNet的1000类→训练→只能识别这1000类

CLIP的创新：将分类问题转化为**图文匹配问题**——不再问"这是猫还是狗"，而是问"这张图最匹配'一只猫的照片'还是'一只狗的照片'"。

```
传统方案: 图片 → CNN → 1000类Softmax → "golden retriever"
CLIP方案:  图片 → 图像编码器 → 512维向量
            "a photo of a dog" → 文本编码器 → 512维向量
            余弦相似度 → 最匹配的文本 → "dog"
```

### 2.2 CLIP架构

```
┌─────────────────────┐     ┌─────────────────────┐
│   图像编码器(ViT)    │     │  文本编码器(Transformer) │
│        ↓             │     │        ↓              │
│   512维图像向量       │     │   512维文本向量        │
└────────┬─────────────┘     └────────┬─────────────┘
         └──────────┬──────────────┘
              对比学习损失
        拉近匹配对 + 推开不匹配对
```

**双编码器 + 对比学习：**

训练数据：4亿个(图像, 文本)对
- 正样本：匹配的图文对(狗的照片+"一只狗")
- 负样本：同一batch内所有其他N×(N-1)个不匹配组合
- 损失函数：对称交叉熵(同时优化I→T和T→I)

### 2.3 零样本分类 **（作业重点）**

```python
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# 零样本分类：不需要任何训练数据
image = Image.open("cat.jpg")
labels = ["a photo of a cat", "a photo of a dog", "a photo of a bird"]

inputs = processor(text=labels, images=image, return_tensors="pt", padding=True)
outputs = model(**inputs)

# logits_per_image[0] = [cat_score, dog_score, bird_score]
probs = outputs.logits_per_image.softmax(dim=1)
predicted_class = labels[probs.argmax()]
```

**关键洞察：** CLIP预训练后无需微调，直接将类别名转换为自然语言描述即可分类——这是零样本能力的本质。在ImageNet上准确率超越有监督训练的ResNet-50。

### 2.4 跨模态检索实现

```
以文搜图: "奔跑的狗" → CLIP文本编码 → 512维向量 → 与图库所有图片向量余弦相似度 → Top-K
以图搜文: 上传图片 → CLIP图像编码 → 512维向量 → 与文本库所有文本向量余弦相似度 → Top-N
```

Flickr30K数据集上召回率达85%+。

> [!TIP] 面试扩展
> - **常见追问**：CLIP的对比学习为什么有效？→ batch内负采样的巧妙之处：不需要手动构造负样本，同一batch中的其他图文对自然都是"错的匹配"，训练效率极高。
> - **对比概念**：CLIP vs 传统CNN分类——CLIP是开放域(任意类别)，CNN是封闭域(固定类别)。但CLIP对细粒度分类(如区分200种鸟类)准确率低于专用模型。
> - **业界实践**：HuggingFace提供多个CLIP变体：ViT-B/32(最快)、ViT-L/14(最准)、ViT-H/14(最强)。中文CLIP推荐使用"Chinese-CLIP"(OFA-Sys)。

---

## 三、LLaVA与多模态大模型

### 3.1 LLaVA架构

```
图像 → CLIP视觉编码器 → 视觉特征 → Projector(对齐到LLM空间) → 大语言模型 → 文本回答
```

**三段式架构：** Vision Encoder(CLIP) + Projector(MLP/线性层) + LLM(Llama/Vicuna)

### 3.2 LLaVA超越CLIP的能力

| 能力 | CLIP | LLaVA |
|------|------|-------|
| 图文匹配 | ✓ | ✓ |
| 图像细节描述(物体数量/空间关系) | ✗ | ✓ |
| 因果推理(基于图片推理) | ✗ | ✓ |
| 多轮视觉对话 | ✗ | ✓ |
| 跨模态知识迁移(图片→解题) | ✗ | ✓ |

> [!TIP] 面试扩展
> - **常见追问**：LLaVA和GPT-4V的区别？→ LLaVA是开源方案(学术)，GPT-4V是商业闭源。架构类似但GPT-4V训练数据更多、能力更强。2024年开源多模态模型快速追赶。

---

## 四、生成式AI：文生图/视频

| 技术 | 代表模型 | 核心方法 | 能力 |
|------|----------|----------|------|
| **文生图** | Stable Diffusion, Midjourney | 扩散模型(噪声→逐步去噪) | 512×512, ~2.4秒 |
| **文生3D** | DreamFusion | 扩散模型+NeRF | 文字描述→3D模型 |
| **文生视频** | Sora | 扩散Transformer | 数秒连贯视频 |
| **CLIP实践** | 图文检索引擎 | 对比学习+cos相似度 | 跨模态搜索 |

**扩散模型原理：** 前向过程(逐步加噪)→反向过程(学习去噪)→生成时从纯噪声开始→逐步去噪→生成目标图像。

> [!TIP] 面试扩展
> - **常见追问**：Stable Diffusion为什么能在消费级GPU上运行？→ 在潜空间(Latent Space)而非像素空间做扩散，将计算量从512×512像素降至64×64潜变量，大幅减小计算需求。
> - **业界实践**：ControlNet通过额外输入(边缘图/深度图/姿态)控制Stable Diffusion的生成，是AIGC商业落地的关键技术。

---

## 本周要点速查

1. **多模态**：整合文本+图像+声音等不同模态，突破单一模态限制
2. **CLIP架构**：ViT图像编码器 + Transformer文本编码器 + 对比学习
3. **CLIP训练**：4亿图文对，batch内负采样，对称交叉熵损失
4. **零样本分类**：类别→自然语言描述("a photo of a cat")→图文匹配
5. **LLaVA**：CLIP视觉编码 + Projector + LLM，支持视觉对话和推理
6. **文生图**：扩散模型(噪声→去噪)，潜空间加速，Stable Diffusion
7. **CLIP检索**：以文搜图/以图搜文，Flickr30K召回率85%+
8. **对比学习**：拉近匹配对+推开不匹配对，batch内负采样

### 高频面试题
- CLIP如何实现零样本分类？
- CLIP的对比学习损失函数？batch内负采样的巧妙之处？
- LLaVA的三段式架构及各组件作用？
- 扩散模型的基本原理(加噪+去噪)？
- CLIP和传统CNN在图像分类上的本质区别？

### 实践建议
- 用HuggingFace CLIP实现零样本图像分类
- 构建CLIP图文互搜系统
- 体验Stable Diffusion/ComfyUI的文生图
- 了解LLaVA/GPT-4V的多模态对话能力
