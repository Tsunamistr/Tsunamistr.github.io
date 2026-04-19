# 本地化部署指南：数据安全与成本控制

---

## 一、为什么要本地部署

| 优势 | 说明 | 适用场景 |
|------|------|----------|
| **数据隐私** | 数据不经过第三方，满足GDPR | 金融/医疗/个人隐私 |
| **成本效益** | 一次硬件投入，推理成本趋近于零 | 长期高频调用(省API费60%+) |
| **离线运行** | 无网络也能服务 | 军事/野外/网络不稳定环境 |
| **深度定制** | 可微调、修改架构 | 特定任务优化 |
| **合规可控** | 自主掌控数据流向 | 强监管行业审计 |

---

## 二、QLoRA — 消费级GPU微调大模型

### 2.1 核心创新

```
LoRA:        W₀·x + B·A·x    (FP16原始权重+低秩适配器)
QLoRA:      量化(INT4)·x + B·A·x   (NF4量化权重75%+LoRA)
```

| 组件 | 作用 |
|------|------|
| **NF4量化** | 将FP16权重压缩为4-bit，显存降75% |
| **双重量化** | 对量化常量本身再做量化 |
| **分页优化器** | 内存峰值时自动卸载到CPU |

**效果：** Llama-2-7B从48GB→12GB显存，RTX 3090上可微调65B模型。

### 2.2 依赖库

```python
from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,              # 4-bit量化加载
    bnb_4bit_quant_type="nf4",      # NormalFloat4
    bnb_4bit_use_double_quant=True, # 双重量化
)
```

---

## 三、GGUF与Ollama — 跨平台推理

### 3.1 GGUF格式

`llama.cpp`项目推出的高效量化格式，支持4/5/8-bit量化，针对CPU推理深度优化(也兼容GPU)。

```
微调后的模型 → llama.cpp转换 → .gguf文件 → CPU/GPU混合推理 → 20-30%加速
```

支持x86/ARM/Apple Silicon/CUDA，一次转换多端部署。

### 3.2 Ollama — 一键本地部署

**核心理念：** 一个命令，搞定一切。类似Docker体验，封装环境配置和模型管理。

```bash
# 安装后直接运行
ollama run llama3       # 自动下载+启动对话
ollama run qwen:4b      # 指定模型

# 常用命令
ollama list             # 查看本地模型
ollama pull qwen:14b    # 下载模型
ollama rm model_name    # 删除模型
```

### 3.3 Modelfile定制模型

```
FROM qwen:4b
SYSTEM "你是精通中国古诗词的AI助手，回答专业严谨，引用诗词原文。"
PARAMETER temperature 0.8
```

```bash
ollama create poetry-assistant -f Modelfile
ollama run poetry-assistant
```

### 3.4 本地API调用

Ollama默认在`localhost:11434`暴露API，兼容OpenAI格式：

```python
import requests
response = requests.post("http://localhost:11434/api/generate", json={
    "model": "qwen:4b",
    "prompt": "解释量子计算",
    "stream": False
})
```

> [!TIP] 面试扩展
> - **常见追问**：QLoRA和LoRA的区别？→ QLoRA=NF4量化+双重量化+分页优化器，将显存需求再降75%。都是参数高效微调，但QLoRA让消费级硬件可用。
> - **对比概念**：GGUF vs ONNX→GGUF专为大语言模型CPU推理优化(llama.cpp生态)，ONNX通用跨框架。GGUF更适合LLM本地部署。
> - **业界实践**：Ollama+Open WebUI = 类ChatGPT的本地私有化方案，零数据泄露。硬件建议8GB显存起步。

---

## 本周要点速查

1. **本地部署五优势**：隐私/成本/离线/定制/合规
2. **QLoRA**：NF4量化(75%)+双重量化+分页优化器→单卡微调65B
3. **GGUF**：llama.cpp量化格式，CPU推理优化，20-30%加速
4. **Ollama**：一键部署，`ollama run`自动下载+启动+API
5. **Modelfile**：定制角色/参数/系统提示
6. **API端口**：localhost:11434，OpenAI兼容格式

### 🔥 面试题
- 本地部署vs云端API的取舍？
- QLoRA如何让消费级GPU微调大模型？
- GGUF格式的核心优化？
- Ollama和传统模型部署的区别？
