# ACF 与 PACF 的拖尾/截尾对照图

> 配合 [[第8章 使用时间序列分析方法做预报 - 笔记]] 中 8.3.2 节「ACF和PACF定阶准则」的示意图。两张图都把 AR(1) 和 MA(1) 画在一起：**蓝色 = AR(1)**，**红色 = MA(1)**，横轴是滞后阶数 $k$。点击图可以打开编辑器，拖动滑块能看到衰减速度的变化。

## 一、ACF：AR(1) 拖尾，MA(1) 1 阶截尾

```easy-tikz
{
  "v": 4,
  "title": "ACF：AR(1) 拖尾 vs MA(1) 1 阶截尾（a = {a:2}，b = {b:2}）",
  "xmin": "-0.4",
  "xmax": "7.6",
  "ymin": "-0.35",
  "ymax": "1.3",
  "axis_style": "middle",
  "axis_label_x": "k",
  "axis_label_y": "ACF",
  "size_x_cm": 13,
  "size_y_cm": 7,
  "parameters": [
    {"name": "a", "value": 0.6, "min": 0.1, "max": 0.95, "step": 0.01},
    {"name": "b", "value": 0.8, "min": 0.05, "max": 0.95, "step": 0.01}
  ],
  "tools": [
    {
      "type": "segment",
      "name": "S1",
      "path": "P1",
      "color": "blue",
      "dashed": true,
      "thickness": "thin"
    },
    {
      "type": "segment",
      "name": "S2",
      "path": "P2",
      "color": "red",
      "dashed": true,
      "thickness": "thin"
    },
    {
      "type": "points",
      "name": "P1",
      "points": "(0, 1); (1, a); (2, a^2); (3, a^3); (4, a^4); (5, a^5); (6, a^6); (7, a^7)",
      "color": "blue"
    },
    {
      "type": "points",
      "name": "P2",
      "points": "(0, 1); (1, b/(1 + b^2)); (2, 0); (3, 0); (4, 0); (5, 0); (6, 0); (7, 0)",
      "color": "red"
    }
  ],
  "annotations": [
    {
      "x": "2.7",
      "y": "1.16",
      "text": "AR(1)：ACF 指数衰减（拖尾）",
      "color": "blue",
      "size": "small",
      "anchor": "center"
    },
    {
      "x": "4.4",
      "y": "0.3",
      "text": "MA(1)：k≥2 时恒为 0（截尾）",
      "color": "red",
      "size": "small",
      "anchor": "center"
    }
  ]
}
```

- **蓝色 AR(1)**：$\rho_k = a^k$，指数衰减，永远不会突然变成 0，只是越来越小 → **拖尾**
- **红色 MA(1)**：$\rho_1 = b/(1+b^2)$，$k \ge 2$ 起恒为 0 → **1 阶截尾**
- 滑块：$a$ 是 AR(1) 的系数（默认 0.6），$b$ 是 MA(1) 的 $\theta$ 系数（默认 0.8）。$a$ 越大衰减越慢，$b$ 越大 MA(1) 的一阶自相关越明显

## 二、PACF：AR(1) 1 阶截尾，MA(1) 拖尾

```easy-tikz
{
  "v": 4,
  "title": "PACF：AR(1) 1 阶截尾 vs MA(1) 拖尾（a = {a:2}，b = {b:2}）",
  "xmin": "-0.4",
  "xmax": "7.6",
  "ymin": "-0.7",
  "ymax": "1.1",
  "axis_style": "middle",
  "axis_label_x": "k",
  "axis_label_y": "PACF",
  "size_x_cm": 13,
  "size_y_cm": 7,
  "parameters": [
    {"name": "a", "value": 0.6, "min": 0.1, "max": 0.95, "step": 0.01},
    {"name": "b", "value": 0.8, "min": 0.05, "max": 0.95, "step": 0.01}
  ],
  "tools": [
    {
      "type": "segment",
      "name": "S1",
      "path": "P3",
      "color": "blue",
      "dashed": true,
      "thickness": "thin"
    },
    {
      "type": "segment",
      "name": "S2",
      "path": "P4",
      "color": "red",
      "dashed": true,
      "thickness": "thin"
    },
    {
      "type": "points",
      "name": "P3",
      "points": "(1, a); (2, 0); (3, 0); (4, 0); (5, 0); (6, 0); (7, 0)",
      "color": "blue"
    },
    {
      "type": "points",
      "name": "P4",
      "points": "(1, b(1 - b^2)/(1 - b^4)); (2, -b^2(1 - b^2)/(1 - b^6)); (3, b^3(1 - b^2)/(1 - b^8)); (4, -b^4(1 - b^2)/(1 - b^10)); (5, b^5(1 - b^2)/(1 - b^12)); (6, -b^6(1 - b^2)/(1 - b^14)); (7, b^7(1 - b^2)/(1 - b^16))",
      "color": "red"
    }
  ],
  "annotations": [
    {
      "x": "3.6",
      "y": "0.78",
      "text": "AR(1)：k≥2 时恒为 0（1 阶截尾）",
      "color": "blue",
      "size": "small",
      "anchor": "center"
    },
    {
      "x": "4.6",
      "y": "-0.55",
      "text": "MA(1)：正负交替、逐渐衰减（拖尾）",
      "color": "red",
      "size": "small",
      "anchor": "center"
    }
  ]
}
```

- **蓝色 AR(1)**：$\varphi_{11} = a$，$k \ge 2$ 起恒为 0 → **1 阶截尾**
- **红色 MA(1)**：$\varphi_{kk} = -(-b)^k (1-b^2)/(1-b^{2k+2})$，正负交替并逐渐衰减 → **拖尾**
- 把两张图合起来看，就是课本里那张定阶表的图形版

## 三、和课本定阶表对照

| 模型 | ACF | PACF | 在本页图上 |
|------|-----|------|-----------|
| AR($p$) | 拖尾 | $p$ 阶截尾 | 图一蓝线 / 图二蓝点 |
| MA($q$) | $q$ 阶截尾 | 拖尾 | 图一红点 / 图二红线 |
| ARMA($p$, $q$) | 拖尾 | 拖尾 | 两者叠加 |

## 四、读图提醒

- 实际 ACF/PACF 只在**整数**滞后 $k$ 处取值，图中的虚线只是把相邻的点连起来方便看走势，不是连续函数
- MA(1) 的 PACF 理论式与各个点的坐标是**手写进图里的**（插件不做推导），$b$ 一变，所有点会跟着重新计算
- 课本的两个补充：样本长度一般要大于 50 才比较精确；ACF/PACF 只能定出 AR 和 MA 的阶，ARMA 的阶实际操作中仍要看 **AIC/BIC**
