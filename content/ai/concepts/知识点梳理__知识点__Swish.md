# Swish (SiLU)

## 定义

$$
\text{Swish}(x)=x\cdot\sigma(x)=\frac{x}{1+e^{-x}}
$$

（SiLU 是独立发现、公式相同的激活函数）

```mathpad
plot(x/(1+exp(-x)), [-6,6], [-0.5,6])==?
```

## 核心特性

| 属性 | 说明 |
|------|------|
| **输出范围** | 下方有界（最小值约 $-0.28$），上方无界 |
| **非单调** | 在负半轴有下凹，不像 ReLU 单调 |
| **平滑性** | 处处可导，无折点 |
| **导数** | $\text{Swish}'(x)=\sigma(x)+\text{Swish}(x)(1-\sigma(x))$ |
| **门控解释** | 即"输入 × sigmoid 门"，类似 [[GELU]] 的软门控 |

## 由 NAS 发现

2017 年 Google Brain 用**神经架构搜索（NAS）**自动搜索激活函数时发现 Swish：在深层网络（>40 层）上略优于 ReLU。

> [!TIP] 面试扩展
>
> - **应用场景**：MobileNetV3、EfficientNet 等深层 CNN；与 GELU 形状相似，二者选一即可。
> - **常见追问**：Swish 与 ReLU 的区别？→ Swish 无界单调但不是线性、负半轴有微小负输出；梯度在 0 附近更平滑，避免 ReLU 的死亡神经元。
> - **对比概念**：GELU 用 $\Phi(x)$ 做门控，Swish 用 $\sigma(x)$ 做门控——前者有概率论解释，后者有 LSTM 门控基因；数学上 $x\sigma(x)$ 就是 $\text{SiLU}$。
