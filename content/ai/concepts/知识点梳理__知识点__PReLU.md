# PReLU

## 定义

$$
f(x)=\max(\alpha x,\ x)=\begin{cases}x, & x>0\\ \alpha x, & x\le 0\end{cases}
$$

其中负斜率 $\alpha$ 是**可学习参数**（下图为 $\alpha=0.25$ 示例）：

```mathpad
plot(max(0.25*x,x), [-5,5], [-1.5,5])==?
```

## 核心特性

| 属性 | 说明 |
|------|------|
| **输出范围** | $(-\infty, +\infty)$ |
| **负斜率可学习** | $\alpha$ 随反向传播更新，自动适应数据分布 |
| **参数量** | 每通道/每神经元可共享一个 $\alpha$，仅增加极少量参数 |
| **相比 Leaky ReLU** | 不需要手工调超参数 $\alpha$ |

## 与 Leaky ReLU 的关系

- **[[Leaky ReLU]]**：$\alpha$ 固定为 0.01（超参数）。
- **PReLU**：$\alpha$ 可学习——相当于"自动调参版 Leaky ReLU"。
- 若训练后 $\alpha$ 收敛到接近 0，等价于 ReLU；收敛到 0.01 附近，等价于 Leaky ReLU。

> [!TIP] 面试扩展
>
> - **应用场景**：需要自适应负斜率的数据；参数量敏感任务中每层共享单个 $\alpha$。
> - **常见追问**：$\alpha$ 的梯度怎么来？→ 与权重同源，$\frac{\partial L}{\partial\alpha}=\sum_{x_i\le0}\frac{\partial L}{\partial f(x_i)}x_i$，用 SGD/Adam 更新。
> - **业界实践**：PReLU 首次由何恺明（Kaiming He）在 2015 年提出，与 He 初始化配套使用；实际中 Leaky ReLU 更常用，PReLU 在小模型上收益更明显。
