# 轻量级神经网络低光照图像增强创新方案与实施细则

## 1. 现状与问题分析
*   **当前指标**：PSNR $\approx$ 21dB，SSIM 指标待优化。
*   **核心痛点**：
    1.  **亮度恢复不足/过曝**：缺乏对局部曝光的精细控制。
    2.  **结构纹理丢失**：导致 PSNR 上不去。
    3.  **色彩偏移**：增强后图像色调与 GT (Ground Truth) 不一致。

## 2. 详细改进方案

### 2.1 损失函数重构 (Loss Function Redesign) - 优先级：高

我们将构建一个更鲁棒的复合损失函数 $L_{total}$：

$$L_{total} = \lambda_{char} L_{char} + \lambda_{ssim} L_{ssim} + \lambda_{per} L_{per} + \lambda_{color} L_{color} + \lambda_{spa} L_{spa} + \lambda_{exp} L_{exp}$$

**具体步骤：**

1.  **空间一致性损失 ($L_{spa}$)**
    *   **定义**：计算图像在上下左右四个方向梯度的平均差异。
    *   **公式**：
        $$L_{spa} = \frac{1}{N} \sum_{i=1}^{N} \sum_{j \in \Omega(i)} (|\nabla_{j} Y_i| - |\nabla_{j} I_i|)^2$$
        其中 $Y$ 为增强图，$I$ 为输入低光图，$\Omega(i)$ 表示像素 $i$ 的邻域（上下左右）。
    *   **实现**：在 `utils.py` 中，使用固定权重的卷积核（Laplacian 或 Sobel 算子）提取梯度图进行对比。
    *   **预期**：增强边缘锐度，提升 SSIM。

2.  **曝光控制损失 ($L_{exp}$)**
    *   **定义**：将图像分块（如 $16 \times 16$），计算局部平均亮度与目标亮度 $E$ (通常取 0.6) 的距离。
    *   **公式**：
        $$L_{exp} = \frac{1}{M} \sum_{k=1}^{M} | \text{mean}(Y_k) - E |$$
    *   **实现**：在 `utils.py` 中，使用 `AveragePooling` 实现分块均值计算。
    *   **预期**：解决局部过暗或过曝，提升整体视觉观感。

3.  **权重调整**：建议初始权重设置为 $\lambda_{spa}=0.1, \lambda_{exp}=0.1$，其他保持不变。

### 2.2 数据增强策略优化 (Data Augmentation) - 优先级：中

**具体步骤：**

1.  **随机旋转 (Random Rotation)**
    *   在 `data_loaders/lol_v1.py` 中，将原有的仅 90 度倍数旋转，改为 `transforms.RandomRotation(degrees=15)`。这能让网络学习到旋转不变性，适应更多角度的光照。
2.  **色彩抖动 (Color Jitter) 增强**
    *   适当增大 Hue (色相) 的抖动范围（例如从 0.05 增至 0.1），迫使网络更关注亮度和结构，减少对特定色彩的过拟合，间接改泛化时的偏色。

### 2.3 网络架构微调 (Architecture Tuning) - 优先级：中

**具体步骤：**

1.  **激活函数统一 (GELU)**
    *   在 `model/blocks.py` 和 `model/IAT_main.py` 中，将所有的 `nn.ReLU` 和 `nn.LeakyReLU` 替换为 `nn.GELU`。
    *   **理由**：GELU 在处理负值时有平滑的非线性过渡，且具有随机正则化效果，已被证明在 Transformer 类架构（本项目基于 Transformer）中优于 ReLU。

2.  **学习率策略调整**
    *   保持 Warmup + Cosine Annealing 策略，但建议将 `min_lr` 调低一个数量级（至 $1e-7$），让模型在训练后期能更精细地收敛。

## 3. 分阶段实施路线图 (Roadmap)

为了科学地验证每个创新点的有效性，我们将分三个阶段进行实验：

**阶段一：损失函数优化 (Loss Optimization)**
1.  **任务**：在 `utils.py` 中实现 `L_spa` 和 `L_exp`，并更新 `EnhancedCombinedLoss`。
2.  **配置**：仅修改 Loss，使用原数据增强和原模型架构。
3.  **目标**：验证 PSNR 是否提升至 21.5-22.0，偏色是否改善。

**阶段二：数据增强增强 (Data Augmentation)**
1.  **任务**：修改 `data_loaders/lol_v1.py`，加入随机旋转。
2.  **配置**：基于阶段一的 Loss，加入新增强。
3.  **目标**：提升模型的泛化性，验证集 PSNR 稳定在 22.0+。

**阶段三：架构与超参微调 (Architecture & Hyperparams)**
1.  **任务**：全局替换激活函数为 GELU；调整 LR 策略。
2.  **配置**：全量改进方案。
3.  **目标**：冲击 SOTA，目标 PSNR > 23.0。

## 4. 验证与总结
*   每阶段训练结束后，运行 `evaluation.py` (需确保存在或编写) 对测试集进行全量评估。
*   对比生成的图像与 GT，重点观察暗部细节恢复情况和色彩还原度。
*   最终撰写实验报告，记录各阶段指标变化。
