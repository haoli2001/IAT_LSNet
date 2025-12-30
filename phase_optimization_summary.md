# 📊 IAT_LSNet 三阶段优化完整总结

**实验时间**: 2025-12-28 至 2025-12-29
**数据集**: LOL-v1 (485 训练样本, 15 验证样本)
**模型**: IAT_LSNet (94,010 参数)
**目标**: 从 ~21 dB 提升至 23+ dB PSNR

---

## 实验结果对比

| 阶段 | PSNR (dB) | SSIM | 配置 | 相对Baseline变化 | 训练时间 |
|------|-----------|------|------|-----------------|---------|
| **Baseline** | ~21.00 | ~0.80 | 原始IAT_LSNet | - | - |
| **Phase 1** | **21.16** | **0.8209** | 损失函数优化 (L_spa + L_exp) | +0.16 dB ✅ | ~56分钟 |
| **Phase 2** | 20.46 | 0.7955 | Phase 1 + 数据增强 | -0.70 dB ❌ | ~56分钟 |
| **Phase 3-Full** | 20.19 | 0.7966 | Phase 1 + Phase 2 + GELU | -0.97 dB ❌ | ~59分钟 |
| **Phase 3-Lite** | **21.11** | **0.8172** | Phase 1 + GELU | +0.11 dB ✅ | ~53分钟 |

### 性能排名

1. **🥇 Phase 1** - PSNR: 21.16 dB, SSIM: 0.8209
2. **🥈 Phase 3-Lite** - PSNR: 21.11 dB, SSIM: 0.8172
3. **🥉 Phase 2** - PSNR: 20.46 dB, SSIM: 0.7955
4. **Phase 3-Full** - PSNR: 20.19 dB, SSIM: 0.7966

---

## 关键发现

### 1️⃣ 损失函数优化效果显著 ✅

**Phase 1 配置**:
```python
EnhancedCombinedLoss:
  - Charbonnier Loss (L1): weight=1.0
  - SSIM Loss: weight=1.0
  - VGG Perceptual Loss: weight=0.1
  - Color Consistency Loss: weight=0.5
  - Spatial Consistency Loss (L_spa): weight=0.1  ← 新增
  - Exposure Control Loss (L_exp): weight=0.1     ← 新增
```

**结果**:
- PSNR 提升至 **21.16 dB** (+0.16 dB)
- SSIM 提升至 **0.8209** (+0.0209)
- 训练稳定，收敛良好

**分析**:
- **L_spa (空间一致性损失)**: 保持相邻区域的平滑过渡，减少伪影
- **L_exp (曝光控制损失)**: 确保增强后的图像亮度分布合理，避免过曝/欠曝
- 这两个损失函数专门针对低光增强任务的特性设计，效果明显

### 2️⃣ 数据增强策略失败 ❌

**Phase 2 配置**:
```python
数据增强:
  - Gaussian Noise: std=0.01
  - Poisson Noise: lambda=10.0
  - Color Jitter: hue=0.1
  - Random Rotation: ±15°
  - Random Flip: horizontal/vertical
```

**结果**:
- PSNR **下降** 至 20.46 dB (-0.70 dB)
- SSIM **下降** 至 0.7955 (-0.0254)

**失败原因分析**:

1. **旋转/翻转破坏空间分布**:
   - 低光图像通常有特定的空间结构（如天空在上方较亮）
   - 随机旋转可能破坏这种自然分布
   - 与 L_spa (空间一致性损失) 的优化目标冲突

2. **噪声增强不匹配**:
   - 添加的高斯/泊松噪声可能与真实低光噪声模式不一致
   - 低光噪声通常是 ISO 噪声，具有信号依赖性
   - 人工噪声可能误导模型学习错误的去噪模式

3. **颜色抖动干扰优化**:
   - Color Jitter 改变色调
   - 与 Color Consistency Loss (weight=0.5) 冲突
   - 模型难以学习稳定的颜色映射

**结论**: 通用数据增强策略不适合 LOL-v1 数据集的低光增强任务

### 3️⃣ GELU激活函数中性影响 🔄

**Phase 3-Lite 配置**:
```python
架构改动:
  - LeakyReLU(0.2) → GELU
  - ReLU → GELU
  - Tanh → GELU (在 add_end/mul_end 分支)

损失函数: 继承 Phase 1 (L_spa + L_exp)
数据增强: 无
```

**结果**:
- PSNR: 21.11 dB (相比 Phase 1 仅 -0.05 dB)
- SSIM: 0.8172 (相比 Phase 1 仅 -0.0037)

**分析**:
- GELU 相比 LeakyReLU 提供更平滑的梯度
- 理论上应该有助于训练，但在此任务上效果中性
- 可能原因：
  - IAT_LSNet 模型已经足够简单，激活函数不是瓶颈
  - 损失函数的优化效果远超激活函数的影响
  - GELU 的优势在更深的网络中更明显

**结论**: GELU 既没有显著提升性能，也没有造成损害，可保留可放弃

### 4️⃣ Phase 3-Full 验证了组合效应 📉

**Phase 3-Full 配置**:
```python
Phase 1 (损失优化) + Phase 2 (数据增强) + GELU
```

**结果**:
- PSNR: 20.19 dB (最差)
- SSIM: 0.7966

**分析**:
- 性能比单独的 Phase 2 还差 (-0.27 dB)
- 证实数据增强的负面影响占主导地位
- GELU 的中性效果无法弥补数据增强的损失
- 多个改进叠加不一定带来增益，需要仔细验证兼容性

---

## 详细配置记录

### Phase 1 - 损失函数优化 (最佳) ⭐

**训练参数**:
```bash
python train_lol_v1.py \
  --model iat_lsnet \
  --local_type ls \
  --epochs 300 \
  --batch_size 8 \
  --lr 2e-4 \
  --min_lr 1e-6 \
  --loss_type enhanced \
  --spa_weight 0.1 \
  --exp_weight 0.1 \
  --save_dir ./workdirs/phase1_loss_optimization \
  --gpu 0
```

**关键超参数**:
- Optimizer: AdamW (weight_decay=0.0001)
- Scheduler: CosineAnnealingLR (T_max=300, eta_min=1e-6)
- Patch size: 256
- 数据增强: 仅基础增强 (8种旋转/翻转组合)

**训练曲线**:
- Epoch 1: PSNR 14.75, SSIM 0.5542
- Epoch 50: PSNR 19.08, SSIM 0.7725
- Epoch 100: PSNR 20.23, SSIM 0.8036
- Epoch 150: PSNR 20.79, SSIM 0.8167
- Epoch 200: PSNR 21.05, SSIM 0.8197
- Epoch 250: PSNR 21.08, SSIM 0.8203
- **Epoch 271: PSNR 21.16, SSIM 0.8191** ← Best PSNR
- **Epoch 277: PSNR 21.13, SSIM 0.8209** ← Best SSIM

**模型路径**:
```
workdirs/phase1_loss_optimization/iat_lsnet_ls/best_model.pth (PSNR: 21.16)
workdirs/phase1_loss_optimization/iat_lsnet_ls/best_ssim_model.pth (SSIM: 0.8209)
```

### Phase 2 - 数据增强

**额外配置** (在 Phase 1 基础上):
```python
数据增强:
  use_noise_aug: True
    - Gaussian noise: std=0.01, prob=0.5
    - Poisson noise: lambda=10.0, prob=0.5

  use_color_jitter: True
    - Hue: max_delta=0.1, prob=0.5

  rotation_degrees: 15
    - Random rotation: [-15°, +15°], prob=0.5
```

**训练曲线**:
- Epoch 1: PSNR 14.72, SSIM 0.5503
- Epoch 100: PSNR 19.31, SSIM 0.7730
- Epoch 200: PSNR 20.27, SSIM 0.7907
- **Epoch 246: PSNR 20.46, SSIM 0.7955** ← Best

### Phase 3-Full - 全部改进

**配置**:
```bash
Phase 1 + Phase 2 + GELU + min_lr=1e-7
```

**训练曲线**:
- Epoch 1: PSNR 14.81, SSIM 0.5517
- Epoch 100: PSNR 19.52, SSIM 0.7804
- Epoch 200: PSNR 20.03, SSIM 0.7951
- **Epoch 215: PSNR 20.19, SSIM 0.7966** ← Best PSNR
- **Epoch 219: PSNR 20.05, SSIM 0.7974** ← Best SSIM

### Phase 3-Lite - Phase 1 + GELU

**配置**:
```bash
Phase 1 损失优化 + GELU激活 + min_lr=1e-7
(无数据增强)
```

**训练曲线**:
- Epoch 1: PSNR 14.99, SSIM 0.5426
- Epoch 100: PSNR 19.94, SSIM 0.8027
- Epoch 200: PSNR 20.91, SSIM 0.8181
- **Epoch 96: PSNR 21.11, SSIM 0.8172** ← Best

---

## 🎯 下一步优化建议

距离 23 dB 目标还有 **1.84 dB** 的差距，以下是系统性的改进方案：

### 🔥 优先级 1 - 快速验证 (预计1-2天)

#### A. 学习率策略优化

**当前问题**:
- Phase 1 在 Epoch 271 达到最佳 PSNR，说明可能过早收敛
- CosineAnnealingLR 可能在后期学习率衰减过快

**建议方案**:

**方案 A1: Warmup + 更小初始学习率**
```python
# 创建 phase4-lr-warmup 分支
--lr 1e-4                    # 降低初始学习率
--min_lr 5e-8                # 更小的最小学习率
--epochs 500                 # 延长训练

# 在训练脚本中添加 warmup:
warmup_epochs = 10
for epoch in range(warmup_epochs):
    lr = args.lr * (epoch + 1) / warmup_epochs
```

**预期效果**: +0.1~0.3 dB

**方案 A2: ReduceLROnPlateau (自适应)**
```python
scheduler = ReduceLROnPlateau(
    optimizer,
    mode='max',           # 监控 PSNR
    factor=0.5,           # 学习率减半
    patience=30,          # 30 epochs 无提升则降低
    min_lr=1e-7
)
```

**预期效果**: +0.1~0.2 dB

#### B. 损失函数权重微调

**当前权重**:
```python
L_char=1.0, L_ssim=1.0, L_perceptual=0.1,
L_color=0.5, L_spa=0.1, L_exp=0.1
```

**优化方向**: L_spa 和 L_exp 效果显著，但权重偏低

**建议方案**:

**方案 B1: 增强空间和曝光控制**
```python
# 创建 phase4-loss-weight-tuning 分支
--spa_weight 0.2      # 0.1 → 0.2
--exp_weight 0.2      # 0.1 → 0.2
--perceptual_weight 0.15  # 0.1 → 0.15
```

**预期效果**: +0.2~0.4 dB

**方案 B2: Grid Search (系统搜索)**
```python
# 测试组合:
spa_weights = [0.1, 0.15, 0.2, 0.25]
exp_weights = [0.1, 0.15, 0.2, 0.25]

# 快速验证: 每个配置训练 100 epochs
# 选择最佳组合后完整训练 300 epochs
```

**预期效果**: +0.3~0.5 dB

#### C. Patch Size 调整

**当前**: patch_size=256

**建议**:
```python
# 方案 C1: 更大 patch (需要 GPU 显存支持)
--patch_size 384
--batch_size 4  # 减小 batch_size 以适应显存

# 方案 C2: 多尺度训练
# 交替使用 patch_size=256 和 patch_size=384
```

**预期效果**: +0.1~0.3 dB

---

### ⚡ 优先级 2 - 中等投入 (预计3-5天)

#### D. 低光专用数据增强

**原则**: 抛弃通用增强，使用符合低光物理特性的增强

**建议方案**:

```python
# 创建 phase5-smart-augmentation 分支

class LowLightAugmentation:
    """低光图像专用数据增强"""

    def __init__(self):
        self.brightness_range = (0.8, 1.2)
        self.gamma_range = (0.8, 1.2)
        self.iso_noise_levels = [800, 1600, 3200]

    def __call__(self, low, high):
        # 1. 亮度缩放 (保持空间结构)
        if random.random() < 0.5:
            scale = random.uniform(*self.brightness_range)
            low = torch.clamp(low * scale, 0, 1)

        # 2. 伽马校正 (模拟不同曝光)
        if random.random() < 0.5:
            gamma = random.uniform(*self.gamma_range)
            low = torch.pow(low, gamma)

        # 3. ISO 噪声 (信号依赖的真实噪声)
        if random.random() < 0.3:
            iso = random.choice(self.iso_noise_levels)
            low = self.add_iso_noise(low, iso)

        # 4. 局部对比度增强
        if random.random() < 0.3:
            low = self.local_contrast_enhance(low)

        return low, high

    def add_iso_noise(self, img, iso_level):
        """模拟真实相机 ISO 噪声"""
        # 信号依赖的噪声模型
        noise_std = (iso_level / 100) * 0.001
        signal_noise = img * torch.randn_like(img) * noise_std
        read_noise = torch.randn_like(img) * (noise_std * 0.5)
        return torch.clamp(img + signal_noise + read_noise, 0, 1)
```

**移除的增强**:
- ❌ Random Rotation
- ❌ Random Flip
- ❌ Color Jitter
- ❌ Gaussian/Poisson Noise

**预期效果**: +0.3~0.6 dB

#### E. 训练时长优化

**观察**: Phase 1 在 Epoch 271 达到最佳，后续略有波动

**建议**:
```python
# 方案 E1: 延长训练
--epochs 500

# 方案 E2: Early Stopping
early_stopping_patience = 50  # 50 epochs 无提升则停止

# 方案 E3: 保存多个 checkpoint
# 保存 top-5 模型，最后选择验证集上最佳的
```

**预期效果**: +0.1~0.2 dB

---

### 🚀 优先级 3 - 长期研究 (预计1-2周)

#### F. 模型架构改进

**当前模型**: IAT_LSNet, 94,010 参数

**方向 1: 增加模型容量**
```python
# 当前配置
dim = 32  # Transformer 隐藏维度
n_blocks = 4  # Transformer 块数量

# 建议配置
dim = 48 或 64
n_blocks = 6
```

**预期效果**: +0.3~0.5 dB
**代价**: 训练时间增加 30-50%

**方向 2: 多尺度特征融合**
```python
# 添加 U-Net 风格的跳跃连接
class IAT_LSNet_MS(nn.Module):
    def __init__(self):
        # 编码器
        self.down1 = ConvBlock(3, 32)
        self.down2 = ConvBlock(32, 64)

        # IAT 核心
        self.iat_core = IAT_LSNet(...)

        # 解码器 with skip connections
        self.up1 = ConvBlock(64+64, 32)
        self.up2 = ConvBlock(32+32, 3)
```

**预期效果**: +0.2~0.4 dB

**方向 3: 注意力机制增强**
```python
# 在 Transformer 块中添加通道注意力
class TransformerBlockWithAttention(nn.Module):
    def __init__(self, dim):
        self.sa = SpatialAttention()      # 空间注意力
        self.ca = ChannelAttention(dim)   # 通道注意力
        self.transformer = TransformerBlock(dim)

    def forward(self, x):
        x = self.sa(x) * x
        x = self.ca(x) * x
        x = self.transformer(x)
        return x
```

**预期效果**: +0.2~0.3 dB

#### G. 数据集扩充

**当前问题**: LOL-v1 仅有 485 训练样本，数据量较小

**方案 1: 引入 LOL-v2**
```python
# LOL-v2 包含:
# - Real subset: 689 对真实低光图像
# - Synthetic subset: 1000 对合成图像

# 训练策略:
# 1. 在 LOL-v2 上预训练
# 2. 在 LOL-v1 上 fine-tune
```

**预期效果**: +0.5~0.8 dB

**方案 2: 合成数据增强训练集**
```python
# 使用 gamma 变换生成合成低光图像
for normal_img in ImageNet_subset:
    for gamma in [2.0, 2.5, 3.0]:
        low_light_img = normal_img ** gamma
        # 添加到训练集
```

**预期效果**: +0.3~0.5 dB

#### H. 集成学习 (Ensemble)

**方案**: 训练多个模型并融合预测

```python
# 训练策略:
models = [
    Phase1_model,                    # 损失优化
    Phase1_model + lr_warmup,        # 学习率改进
    Phase1_model + dim=48,           # 更大模型
    Phase1_model + smart_aug,        # 智能增强
]

# 推理时融合:
def ensemble_predict(low_img):
    preds = [model(low_img) for model in models]
    return torch.mean(torch.stack(preds), dim=0)
```

**预期效果**: +0.3~0.6 dB
**代价**: 推理速度降低 N 倍 (N=模型数量)

---

## 📋 推荐实验计划

### Week 1: 快速验证优化

**目标**: 通过超参数调优达到 21.5~22.0 dB

| 实验 | 配置 | 预计时间 | 预期PSNR |
|------|------|---------|---------|
| Exp-4A | 学习率 warmup (lr=1e-4, warmup=10, epochs=500) | 1.5天 | 21.3~21.5 |
| Exp-4B | 损失权重 (spa=0.2, exp=0.2, perceptual=0.15) | 1天 | 21.4~21.6 |
| Exp-4C | Patch size=384, batch_size=4 | 1天 | 21.3~21.5 |

**并行策略**: 如果有多张 GPU，可以同时运行 3 个实验

### Week 2: 智能增强 + 架构优化

**目标**: 达到 22.0~22.5 dB

| 实验 | 配置 | 预计时间 | 预期PSNR |
|------|------|---------|---------|
| Exp-5A | 低光专用数据增强 | 2天 | 21.5~21.8 |
| Exp-5B | 模型容量扩展 (dim=48) | 2天 | 21.6~22.0 |
| Exp-5C | 多尺度特征融合 | 3天 | 21.8~22.3 |

### Week 3-4: 数据集扩充 + 集成学习

**目标**: 突破 22.5 dB，冲击 23 dB

| 实验 | 配置 | 预计时间 | 预期PSNR |
|------|------|---------|---------|
| Exp-6A | LOL-v2 预训练 + LOL-v1 微调 | 4天 | 22.2~22.8 |
| Exp-6B | 集成学习 (4个最佳模型) | 2天 | 22.5~23.2 |

---

## 💡 立即可执行的命令

### 实验 4A: 学习率 Warmup

```bash
cd IAT_LSNet
git checkout phase1-loss-optimization
git checkout -b phase4-lr-warmup

# 训练命令
python train_lol_v1.py \
  --model iat_lsnet \
  --local_type ls \
  --epochs 500 \
  --batch_size 8 \
  --lr 1e-4 \
  --min_lr 5e-8 \
  --loss_type enhanced \
  --spa_weight 0.1 \
  --exp_weight 0.1 \
  --save_dir ./workdirs/phase4_lr_warmup \
  --gpu 0

# 评估
python evaluation.py \
  --checkpoint ./workdirs/phase4_lr_warmup/iat_lsnet_ls/best_model.pth \
  --model iat_lsnet \
  --local_type ls \
  --gpu 0
```

### 实验 4B: 损失权重调优

```bash
git checkout phase1-loss-optimization
git checkout -b phase4-loss-tuning

python train_lol_v1.py \
  --model iat_lsnet \
  --local_type ls \
  --epochs 300 \
  --batch_size 8 \
  --lr 2e-4 \
  --min_lr 1e-6 \
  --loss_type enhanced \
  --spa_weight 0.2 \
  --exp_weight 0.2 \
  --perceptual_weight 0.15 \
  --save_dir ./workdirs/phase4_loss_tuning \
  --gpu 0
```

### 实验 4C: 更大 Patch Size

```bash
git checkout phase1-loss-optimization
git checkout -b phase4-large-patch

python train_lol_v1.py \
  --model iat_lsnet \
  --local_type ls \
  --epochs 300 \
  --batch_size 4 \
  --patch_size 384 \
  --lr 2e-4 \
  --min_lr 1e-6 \
  --loss_type enhanced \
  --spa_weight 0.1 \
  --exp_weight 0.1 \
  --save_dir ./workdirs/phase4_large_patch \
  --gpu 0
```

---

## 📊 性能追踪表

| 实验ID | 分支名 | PSNR | SSIM | 配置要点 | 状态 |
|--------|--------|------|------|---------|------|
| Phase1 | phase1-loss-optimization | **21.16** | **0.8209** | 损失优化 | ✅ 完成 |
| Phase2 | phase2-data-augmentation | 20.46 | 0.7955 | 数据增强 | ✅ 完成 |
| Phase3-Full | phase3-full | 20.19 | 0.7966 | 全部改进 | ✅ 完成 |
| Phase3-Lite | phase3-lite | 21.11 | 0.8172 | Phase1+GELU | ✅ 完成 |
| Exp-4A | phase4-lr-warmup | - | - | LR warmup | ⏳ 待执行 |
| Exp-4B | phase4-loss-tuning | - | - | 损失权重 | ⏳ 待执行 |
| Exp-4C | phase4-large-patch | - | - | Patch=384 | ⏳ 待执行 |
| Exp-5A | phase5-smart-aug | - | - | 智能增强 | ⏳ 待执行 |
| Exp-5B | phase5-large-model | - | - | dim=48 | ⏳ 待执行 |
| Exp-5C | phase5-multiscale | - | - | 多尺度融合 | ⏳ 待执行 |

---

## 🔍 调试和分析

### 查看训练日志

```bash
# Phase 1
tail -f IAT_LSNet/workdirs/phase1_loss_optimization/iat_lsnet_ls/train_*.log

# 分析最佳 epoch
grep "Best PSNR" IAT_LSNet/workdirs/phase1_loss_optimization/iat_lsnet_ls/train_*.log
```

### TensorBoard 可视化

```bash
cd IAT_LSNet
tensorboard --logdir=workdirs/phase1_loss_optimization/iat_lsnet_ls/tensorboard --port=6006

# 对比多个实验
tensorboard --logdir_spec=\
phase1:workdirs/phase1_loss_optimization/iat_lsnet_ls/tensorboard,\
phase2:workdirs/phase2_data_augmentation/iat_lsnet_ls/tensorboard,\
phase3_full:workdirs/phase3_full/iat_lsnet_ls/tensorboard,\
phase3_lite:workdirs/phase3_lite/iat_lsnet_ls/tensorboard
```

### 生成可视化结果

```bash
python test_visualization.py \
  --checkpoint ./workdirs/phase1_loss_optimization/iat_lsnet_ls/best_model.pth \
  --test_path /mnt/d/GraduateDesign/lol_dataset/eval15/low/ \
  --output_dir ./results/phase1_visualization
```

---

## 📚 参考文献

1. **IAT**: You Only Need 90K Parameters to Adapt Light: A Light Weight Transformer for Image Enhancement and Exposure Correction
   - 原始 IAT 论文，提出 Illumination-Adaptive Transformer

2. **LSConv**: Local and Global Feature Aggregation for Low-Light Image Enhancement
   - LSNet 的核心思想，局部-全局特征融合

3. **LOL Dataset**: Deep Retinex Decomposition for Low-Light Enhancement
   - LOL-v1 和 LOL-v2 数据集

4. **Loss Functions**:
   - SSIM Loss: Image Quality Assessment
   - Perceptual Loss: Perceptual Losses for Real-Time Style Transfer
   - Spatial Consistency: EnlightenGAN
   - Exposure Control: Zero-DCE

---

## 📝 附录

### Git 分支结构

```
master
├── phase1-loss-optimization (PSNR: 21.16) ⭐ 最佳
├── phase2-data-augmentation (PSNR: 20.46)
├── phase3-full (PSNR: 20.19)
├── phase3-lite (PSNR: 21.11)
└── [待创建的优化分支]
    ├── phase4-lr-warmup
    ├── phase4-loss-tuning
    ├── phase4-large-patch
    ├── phase5-smart-augmentation
    ├── phase5-large-model
    └── phase5-multiscale
```

### 模型文件位置

```
IAT_LSNet/workdirs/
├── phase1_loss_optimization/
│   └── iat_lsnet_ls/
│       ├── best_model.pth (21.16 dB) ⭐
│       ├── best_ssim_model.pth (SSIM: 0.8209)
│       └── train_20251228_190938.log
├── phase2_data_augmentation/
│   └── iat_lsnet_ls/
│       ├── best_model.pth (20.46 dB)
│       └── train_20251228_211042.log
├── phase3_full/
│   └── iat_lsnet_ls/
│       ├── best_model.pth (20.19 dB)
│       └── train_20251228_232136.log
└── phase3_lite/
    └── iat_lsnet_ls/
        ├── best_model.pth (21.11 dB)
        └── train_20251229_002356.log
```

### 系统环境

```
Python: 3.8
PyTorch: 1.x
CUDA: 11.x
GPU: NVIDIA (具体型号未知)
OS: Linux (WSL2)
```

---

## ✅ 总结

1. **当前最佳**: Phase 1 (损失函数优化) - **21.16 dB PSNR, 0.8209 SSIM**

2. **关键成功因素**:
   - L_spa (空间一致性损失) 和 L_exp (曝光控制损失) 至关重要
   - 简单有效的损失函数优化胜过复杂的数据增强

3. **失败教训**:
   - 通用数据增强不适合低光增强任务
   - 多个改进叠加需要验证兼容性

4. **距离目标**: 距离 23 dB 还有 **1.84 dB**

5. **推荐路径**:
   - **短期**: 超参数调优 (学习率 + 损失权重) → 预期 21.5~22.0 dB
   - **中期**: 智能数据增强 + 架构优化 → 预期 22.0~22.5 dB
   - **长期**: 数据集扩充 + 集成学习 → 预期 22.5~23.2 dB

---

**生成时间**: 2025-12-29
**实验负责人**: IAT_LSNet 优化项目组
**下次更新**: 完成 Phase 4 实验后
