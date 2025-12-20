# IAT_LSNet: 融合LSNet创新方法的低光照图像增强网络

## 项目概述

本项目将LSNet的核心创新——**Large-Small Convolution (LS Convolution)** 引入到IAT (Illumination-Adaptive Transformer) 框架中，旨在提升低光照图像增强的PSNR指标，同时保持轻量级特性。

## 一、LSNet核心创新点分析

### 1.1 设计理念："See Large, Focus Small"

LSNet提出了一种全新的卷积范式，核心思想是：
- **See Large（看的大）**：使用大核卷积（如7×7）捕获大范围的上下文信息
- **Focus Small（聚焦小）**：基于大核感知生成的动态权重，在小核（如3×3）范围内精细聚合特征

### 1.2 核心模块

#### Large Kernel Perception (LKP) 大核感知模块
```
输入特征 → 1×1卷积 → 7×7深度卷积 → 生成动态权重
```
- 使用7×7深度可分离卷积捕获大范围上下文
- 生成用于后续聚合的空间自适应权重

#### Small Kernel Aggregation (SKA) 小核聚合模块
```
输入特征 + 动态权重 → 3×3范围加权聚合 → 输出特征
```
- 使用LKP生成的权重在3×3范围内进行内容自适应聚合
- 每个空间位置有独立的聚合权重

### 1.3 创新优势

| 特性 | 描述 |
|------|------|
| 内容自适应 | 权重由输入特征动态生成 |
| 空间自适应 | 每个位置有独立的聚合权重 |
| 大感受野 | 7×7大核感知提供广阔视野 |
| 精细聚合 | 3×3小核聚合保留细节 |

---

## 二、IAT设计思路分析

### 2.1 整体架构

IAT采用双分支架构进行低光照图像增强：

```
输入图像 img_low
    │
    ├──► Local_pred ──► mul, add ──► img_local = img_low × mul + add
    │
    └──► Global_pred ──► gamma, color ──► img_high = color_transform(img_local^gamma)
```

### 2.2 Local_pred 局部预测网络

- **功能**：预测乘性因子(mul)和加性因子(add)
- **核心模块**：CBlock_ln（卷积块）
  - 位置编码：3×3深度卷积
  - 注意力：5×5深度卷积
  - FFN：1×1卷积 + GELU + 1×1卷积

### 2.3 Global_pred 全局预测网络

- **功能**：预测全局gamma值和3×3颜色矩阵
- **实现**：下采样 + Query Attention机制

---

## 三、融合方案设计

### 3.1 轻量级LSConv设计

为保持IAT的轻量级特性，设计了轻量级LSConv：

```python
class LightLSConv(nn.Module):
    def __init__(self, dim, lks=5, sks=3, groups=4):
        self.lkp = LightLKP(dim, lks, sks, groups)  # 大核感知
        self.ska = SKA_Pytorch()                     # 小核聚合
        self.bn = nn.BatchNorm2d(dim)
```

**设计要点**：
- 大核尺寸：5×5（原LSNet使用7×7）
- 小核尺寸：3×3
- 分组数：4（减少参数量）
- 纯PyTorch实现SKA（无需Triton依赖）

### 3.2 新CBlock设计

```python
class CBlock_LS(nn.Module):
    # 使用LightLSConv替换原5×5深度卷积
    self.ls_conv = LightLSConv(dim, lks=5, sks=3, groups=4)
```

### 3.3 参数量对比

| 模型 | 参数量 | 增量 |
|------|--------|------|
| IAT (原始) | 91,154 | - |
| IAT_LSNet (ls) | 94,010 | +3.1% |

---

## 四、项目结构

```
IAT_LSNet/
├── model/
│   ├── __init__.py
│   ├── lsconv.py          # LightLKP, SKA_Pytorch, LightLSConv
│   ├── blocks.py          # CBlock_ln, CBlock_LS, CBlock_Hybrid
│   ├── IAT_main.py        # IAT, IAT_LSNet 主模型
│   └── global_net.py      # 全局预测网络
├── data_loaders/
│   ├── __init__.py
│   └── lol_v1.py          # LOL-v1数据集加载器
├── workdirs/              # 训练输出目录
│   └── iat_lsnet_ls/
│       ├── tensorboard/   # Tensorboard日志
│       ├── train_*.log    # 文本日志
│       ├── best_model.pth # 最佳PSNR模型
│       ├── best_ssim_model.pth  # 最佳SSIM模型
│       └── latest.pth     # 最新检查点
├── results/               # 测试结果
│   ├── comparisons/       # 三图对比 (Low | Enhanced | GT)
│   ├── before_after/      # 前后对比 (Low | Enhanced)
│   ├── enhanced/          # 增强图像
│   ├── test_results.txt   # 指标报告
│   └── metrics_summary.png # 指标可视化
├── train_lol_v1.py        # 训练脚本
├── test_visualization.py  # 测试可视化脚本
├── evaluation.py          # 评估脚本
├── utils.py               # 工具函数
├── run_training.sh        # 运行脚本
└── README.md              # 本文档
```

---

## 五、使用说明

### 5.1 环境配置

```bash
# 激活conda环境
conda activate /home/hao/miniconda3/envs/cwnet/envs/IAT
```

### 5.2 训练模型

```bash
cd /mnt/d/GraduateDesign/IAT_LSNet

# 完整训练 (300 epochs)
python train_lol_v1.py \
    --model iat_lsnet \
    --local_type ls \
    --epochs 300 \
    --batch_size 8 \
    --lr 2e-4 \
    --gpu 0
```

**训练参数说明**：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| --model | iat_lsnet | 模型类型 (iat/iat_lsnet) |
| --local_type | ls | 局部网络类型 (ls/hybrid/mixed) |
| --epochs | 300 | 训练轮数 |
| --batch_size | 8 | 批量大小 |
| --lr | 2e-4 | 学习率 |
| --l1_weight | 1.0 | L1损失权重 |
| --ssim_weight | 0.5 | SSIM损失权重 |

### 5.3 查看训练日志

```bash
# 查看文本日志
cat workdirs/iat_lsnet_ls/train_*.log

# 启动Tensorboard
tensorboard --logdir=workdirs/iat_lsnet_ls/tensorboard --port=6006
# 在浏览器打开: http://localhost:6006
```

**Tensorboard记录的指标**：
- Train/Loss, Train/L1_Loss, Train/SSIM_Loss
- Train/PSNR, Train/SSIM, Train/LR
- Val/Loss, Val/L1_Loss, Val/SSIM_Loss
- Val/PSNR, Val/SSIM

### 5.4 测试与可视化

```bash
# 运行测试并生成可视化结果
python test_visualization.py \
    --checkpoint ./workdirs/iat_lsnet_ls/best_model.pth \
    --test_path /mnt/d/GraduateDesign/lol_dataset/eval15/low/ \
    --output_dir ./results \
    --gpu 0
```

**输出结果**：
- `comparisons/`: 三图对比 (Low | Enhanced | GT)
- `before_after/`: 前后对比 (Low | Enhanced)
- `enhanced/`: 仅增强图像
- `test_results.txt`: 详细指标报告
- `metrics_summary.png`: 指标柱状图

---

## 六、实验结果

### 6.1 初步训练结果 (3 epochs测试)

| 指标 | 值 |
|------|-----|
| 平均PSNR | 16.68 dB |
| 平均SSIM | 0.6667 |
| 参数量 | 94,010 |

### 6.2 每张测试图像的指标

| 图像 | PSNR (dB) | SSIM |
|------|-----------|------|
| 1 | 14.92 | 0.6654 |
| 111 | 18.46 | 0.7942 |
| 146 | 19.77 | 0.7748 |
| 179 | 10.28 | 0.5089 |
| 22 | 19.49 | 0.7569 |
| 23 | 16.10 | 0.7010 |
| 493 | 13.12 | 0.4543 |
| 547 | 17.63 | 0.7211 |
| 55 | 15.53 | 0.7231 |
| 665 | 21.12 | 0.6419 |
| 669 | 20.33 | 0.7464 |
| 748 | 16.46 | 0.6603 |
| 778 | 16.37 | 0.5309 |
| 780 | 12.92 | 0.5416 |
| 79 | 17.66 | 0.7794 |
| **平均** | **16.68** | **0.6667** |

*注：以上为3 epoch测试训练的结果，完整300 epoch训练预期PSNR可达23+*

---

## 七、核心代码说明

### 7.1 LightLKP (大核感知)

```python
class LightLKP(nn.Module):
    def __init__(self, dim, lks=5, sks=3, groups=4):
        self.cv1 = nn.Conv2d(dim, dim, 1)           # 特征变换
        self.dw_conv = nn.Conv2d(dim, dim, lks,     # 大核深度卷积
                                 padding=lks//2, groups=dim)
        self.cv2 = nn.Conv2d(dim, sks*sks*(dim//groups), 1)  # 权重生成

    def forward(self, x):
        x = self.act(self.cv1(x))
        x = self.act(self.bn(self.dw_conv(x)))
        w = self.norm(self.cv2(x))  # 生成动态权重
        return w.view(B, dim//groups, sks*sks, H, W)
```

### 7.2 SKA_Pytorch (小核聚合)

```python
class SKA_Pytorch(nn.Module):
    def forward(self, x, w):
        # x: [B, C, H, W] 输入特征
        # w: [B, C//groups, sks*sks, H, W] 动态权重

        # 展开为滑动窗口
        x_unfold = x.unfold(2, sks, 1).unfold(3, sks, 1)

        # 加权聚合
        out = (x_unfold * w_expand).sum(dim=2)
        return out
```

### 7.3 IAT_LSNet (主模型)

```python
class IAT_LSNet(nn.Module):
    def __init__(self, in_dim=3, with_global=True, local_type='ls'):
        self.local_net = Local_pred_LS(in_dim, type=local_type)
        self.global_net = Global_pred(in_channels=in_dim)

    def forward(self, img_low):
        mul, add = self.local_net(img_low)
        img_high = img_low * mul + add

        gamma, color = self.global_net(img_low)
        img_high = color_transform(img_high ** gamma)
        return mul, add, img_high
```

---

## 八、后续工作

1. **完整训练**：运行300 epochs完整训练
2. **参数调优**：尝试不同的lks/sks/groups组合
3. **消融实验**：对比ls/hybrid/mixed不同配置
4. **与原始IAT对比**：验证LSConv带来的性能提升

---

## 九、参考资料

- **LSNet**: See Large, Focus Small: Large-Small Convolution for Efficient Visual Recognition
- **IAT**: Illumination Adaptive Transformer

---

## 更新日志

- **2024-12-19**: 项目初始化
  - 完成LSNet和IAT源码分析
  - 设计并实现轻量级LSConv
  - 完成IAT_LSNet融合模型
  - 实现训练、测试、可视化脚本
  - 完成3 epoch测试训练
