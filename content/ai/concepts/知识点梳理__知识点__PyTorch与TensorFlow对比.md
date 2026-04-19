# PyTorch 与 TensorFlow：异同、选择与发展史

---

## 一、相同点

- 都是 Python 生态的主流深度学习框架
- 都支持自动微分、GPU 加速、分布式训练
- 都有高层 API（PyTorch Lightning / TF Keras）
- 都支持模型部署（TorchServe / TF Serving）

---

## 二、核心差异

| 维度   | PyTorch                                      | TensorFlow                       |
| ---- | -------------------------------------------- | -------------------------------- |
| 计算范式 | **[[静态图与动态图\|动态图]]**（eager-first），定义即执行，调试方便 | 早期静态图，2.0 后加入 Eager，但历史包袱仍在      |
| 代码风格 | Pythonic，接近原生 Python                         | 相对工程化，API 多次调整（1.x→2.x 迁移成本高）    |
| 研究生态 | 学术圈绝对主流，顶会论文 80%+ 用 PyTorch                  | 研究份额持续萎缩                         |
| 部署生产 | TorchScript → TorchServe → ONNX              | TF Serving + TFLite，移动端/嵌入式有传统优势 |
| 社区趋势 | 增长迅猛，Hugging Face、LLaMA 等大模型首选               | 用户流失明显，Keras 转多后端后形势更严峻          |

---

## 三、怎么选

| 场景 | 推荐 | 理由 |
|------|------|------|
| 入门学习 / 学术研究 | **PyTorch** | 社区大、教程多、调试友好 |
| 工业部署（移动端 / 边缘设备） | **TensorFlow** | TF Lite 更成熟（PyTorch Mobile 也在追赶） |
| 工程团队有 TF 历史代码 | **继续 TF 2.x** | 迁移成本太高的话不必强切 |
| 大模型 / 生成式 AI | **PyTorch** | 事实标准，GPT/Llama/Stable Diffusion 全是 PyTorch 原生 |

> **一句话建议**：2024 年以后，除非有特殊移动端/嵌入式部署需求，或接手的是 TF 遗留项目，否则选 **PyTorch**。

---

## 四、发展史

### TensorFlow

| 时间 | 版本/事件 | 关键变化 |
|------|-----------|----------|
| 2011 | **DistBelief**（Google Brain 内部） | 第一代分布式深度学习系统，支持 CPU 集群训练，已具备自动微分和参数服务器概念 |
| 2015.11 | **TensorFlow 0.5 开源** | Jeff Dean 主导，基于 DistBelief 重构；静态计算图（define-then-run），Session.run() 执行 |
| 2016 | TF 0.8 → 0.12 | 加入分布式训练（tf.distribute）、TF-Slim 高层 API；但 API 混乱（tf.nn / tf.layers / tf.contrib 三套并存） |
| 2017.2 | **TF 1.0 正式版** | 确立静态图为核心范式，Keras 被吸收为 tf.keras；TF Serving 发布，定位生产部署 |
| 2018 | **TF 2.0 alpha** | 意识到动态图趋势，全面转向 Eager Execution；Keras 成为唯一推荐高层 API；清理 tf.contrib |
| 2019.9 | **TF 2.0 正式版** | Eager 默认开启，`@tf.function` 可选静态加速；但 1.x→2.x 迁移路径陡峭 |
| 2024 | Keras 3.0 | 支持 JAX/PyTorch/TF 三后端，Keras 独立于 TF，TF 不再是唯一后端 |

**TF 的核心问题**：API 设计哲学摇摆（1.x 静态图 → 2.0 动态图 → 至今两者并存），导致版本碎片化严重，"同一个功能有三个写法"的问题长期存在。

### PyTorch

| 时间 | 版本/事件 | 关键变化 |
|------|-----------|----------|
| 2016.10 | **PyTorch 0.1 发布** | Facebook AI Research (FAIR) 推出，基于 Torch（Lua）的 Python 重写，动态图原生支持 |
| 2017 | PyTorch 0.2-0.3 | 自动求导引擎优化、DataLoader 完善；研究社区迅速拥抱 |
| 2018.5 | **Caffe2 并入 PyTorch** | Facebook 将 Caffe2 团队合并到 PyTorch，成立 PyTorch 1.0 计划，开始补生产部署短板 |
| 2018.12 | **PyTorch 1.0 正式版** | TorchScript（JIT 编译，动态图导出静态图用于部署）；C++ 前端发布 |
| 2019-2020 | PyTorch 1.2-1.7 | TorchScript 成熟、量化训练、PyTorch Mobile、DDP 分布式、混合精度 AMP |
| 2022.9 | **PyTorch 基金会成立** | 从 Meta 剥离，加入 Linux 基金会；AMD/AWS/Google/Microsoft/NVIDIA 成为创始成员 |
| 2023.3 | **PyTorch 2.0** | `torch.compile`（TorchDynamo + TorchInductor），一行代码加速；SDPA 注意力优化 |
| 2024.10 | PyTorch 2.5 | torchao 量化工具包、FlexAttention API、分布式继续增强 |

**PyTorch 的成功逻辑**：一开始就选对了动态图方向，代码风格 Pythonic，研究→生产路径清晰（Eager 写/调试 → torch.compile 优化 → TorchScript/ONNX 导出），没有 1.x→2.0 的 API 断裂。

---

## 五、兴替转折点

```
2016 → PyTorch 出生，TF 一枝独秀
2017 → PyTorch 动态图让研究者用脚投票，学术论文 PyTorch 占比飙升
2018 → TF 急推 2.0 转向 Eager，但势能已失；PyTorch 1.0 补齐部署短板
2020 → HuggingFace 全面拥抱 PyTorch，大模型生态锁定 PyTorch
2022 → PyTorch 从 Meta 独立，成为 Linux 基金会项目，行业话语权确立
2024 → GPT-4/LLaMA/Gemini/Claude 全部 PyTorch 训练，TF 仅剩历史债务用户
```

> **总结**：TensorFlow 赢在工业部署的先发优势，输在 API 设计的反复横跳；PyTorch 赢在一以贯之的设计哲学和学术社区的口碑积累。
