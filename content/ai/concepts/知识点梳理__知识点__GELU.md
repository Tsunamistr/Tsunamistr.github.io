# GELU

## 定义

GELU（Gaussian Error Linear Unit）用标准正态分布的累积分布函数 $\Phi(x)$ 加权输入：

$$
\text{GELU}(x)=x\cdot\Phi(x)=x\cdot\frac{1}{2}\left(1+\text{erf}\left(\frac{x}{\sqrt{2}}\right)\right)
$$

常用近似（Transformer 中实际使用）：$\text{GELU}(x)\approx x\cdot\sigma(1.702x)$

```mathpad
plot(0.5*x*(1+erf(x/sqrt(2))), [-5,5], [-0.5,5])==?
```

## 核心特性

| 属性 | 说明 |
|------|------|
| **输出范围** | $(-\infty, +\infty)$，最小值约 $-0.17$（$x\approx-0.75$） |
| **平滑性** | 处处连续可导，0 附近平滑过渡（不像 ReLU 有折点） |
| **保留负信息** | 负区间仍输出微小负值，梯度始终存在（不死亡） |
| **随机正则视角** | 等价于 $x\cdot\mathbb{I}(x>0)$ 的期望，可看作"随机掩码"的软版本 |

## 与 ReLU 对比

- ReLU 是硬门控（$\max(0,x)$），GELU 是**软门控**（按概率保留输入）。
- GELU 在 0 附近保留微小的负值信息，对注意力机制中细微的权重差异更敏感 → 更利于 Transformer。

> [!TIP] 面试扩展
>
> - **应用场景**：Transformer / BERT / GPT 的 FFN 层默认激活，已取代 ReLU。
> - **常见追问**：为什么 GELU 比 ReLU 在 Transformer 中表现更好？→ 0 附近平滑过渡 + 负区间微小梯度，梯度流更连续，注意力权重更新更细腻。
> - **对比概念**：GELU vs Swish（$x\sigma(x)$）——两者都是"输入 × 门控"，GELU 门控为 $\Phi(x)$，Swish 门控为 $\sigma(x)$，形状高度相似，Swish 也叫 SiLU。
