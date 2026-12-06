# 论文—代码忠实度评估报告

> **评估对象：** *paper*  
> **评估重点：** 论文方法与开源代码之间的实现对应关系、调用证据及功能缺口

## 1. 评估概述

paper

本报告对论文中描述的方法与其开源系统代码进行对比分析，重点判断论文声明的核心算法、处理流程和关键执行条件是否在代码中得到真实实现。

分析过程中，针对论文中的每一个主要方法步骤，在代码仓库中定位其对应实现位置，并进一步比较论文描述与代码实际行为之间是否存在算法缺失、实现差异、额外处理或控制逻辑变化。

本次分析识别出论文中的 6 个主要功能块：

1. 类别相关标签噪声转移矩阵恢复
2. 前向损失校正与增强分类器训练
3. 五折样本外后验生成与软标签二阶段训练
4. 干净验证探针与噪声验证集准确率评估
5. 转移矩阵条件化 ELR 训练
6. 样本外预测集成与标签错误识别输出

各功能块的判断与具体依据如下。

### 执行摘要

| 功能块 | 判断 | 结论摘要 |
|---|:---:|---|
| 类别相关标签噪声转移矩阵恢复 | ![◐](report_assets/grade-half.svg) | 已定位EM Refinement of Label-Flip Transition Rates的对应实现；缺少从类别标签边际分布、pilot model confusion matrix 和 EM refinement 联合恢复稀疏有向类别相关标签转移矩阵的对应函数。 |
| 前向损失校正与增强分类器训练 | ![⬤](report_assets/grade-black.svg) | 已定位CutMix Training Augmentation、Forward-corrected classifier training using the recovered transition…；PF004：CutMix 由 --cutmix 参数控制，属于可选训练配置；train.py 中 ELR 分支不执行 CutMix。该条件分支差异不影响 CutMix 函数本身的存在及调用判定。 |
| 五折样本外后验生成与软标签二阶段训练 | ![⬤](report_assets/grade-black.svg) | 已定位Out-of-Fold Posterior Refinement Stage、Five-fold out-of-fold true-class posterior generation、Soft…；函数对应关系明确：train.py::main 的 refined 模式加载 args.targets，并通过 CIFARNoisy 获取软目标；训练循环使用 target 计算逐样本交叉熵损失，符合…。 |
| 干净验证探针与噪声验证集准确率评估 | ![⬤](report_assets/grade-black.svg) | 已定位Unbiased Clean-Accuracy Estimation from Noisy Confusion、Clean classification accuracy estimation…；eval.py::main 的实际可执行入口调用缺少独立源代码摘录，无法完成要求的函数定义与调用双重引用认证。 |
| 转移矩阵条件化 ELR 训练 | ![⬤](report_assets/grade-black.svg) | 已定位Transition-matrix-conditioned ELR training的对应实现；矩阵条件化 ELR 通过 --elr-forward 显式启用，且需要同时选择 --method elr；该开关默认关闭。因此，普通默认启动配置不自动执行这一实验变体，但对应训练功能已经定义并连接到可…。 |
| 样本外预测集成与标签错误识别输出 | ![⬤](report_assets/grade-black.svg) | 已定位Three-seed predictor ensemble averaging、Out-of-fold prediction-based training-target refinement、O…；PF017：代码允许通过 checkpoint 列表指定集成模型数量，当前证据证明存在预测平均操作，但没有将模型数量固定为三个；这属于参数配置与论文实验设置的一致性问题，不影响函数存在性。 |

**判断符号：** ![⬤](report_assets/grade-black.svg) 表示与论文描述一致；![◐](report_assets/grade-half.svg) 表示部分一致，仍存在功能缺口或证据边界；![◯](report_assets/grade-white.svg) 表示未找到对应实现，或代码实现与论文描述不一致。函数存在或被调用，不代表公式精度、集成方式及最终结果消费链已全部验证。

---

## 2. 论文描述与代码实现对应情况

为避免单元格文字过长导致表格比例失衡，本节仅保留核心目标与主要代码证据；具体实现细节见第 3 节。

| 功能块 | 论文目标 | 主要代码证据 | 判断 |
|:--|:--|:--|:--:|
| **类别相关标签噪声转移矩阵恢复** | 从训练标签类别边际分布、试验模型混淆矩阵及模型后验信息中恢复稀疏的类别相关标签转移矩阵，识别有向类别翻转关系，并通过 EM 一致性检查完善转移率估计，为后续噪声校正提供矩阵。 | `main`；`make_targets.py:11-133`；`make_targets.py:136-137` | ![◐](report_assets/grade-half.svg) |
| **前向损失校正与增强分类器训练** | 将恢复的标签转移矩阵整合到分类器的前向损失函数中，结合可选的 CutMix 数据增强训练配置，支持有向标签翻转校正及完整转移矩阵校正，输出针对干净类别标签进行预测的分类模型。 | `cutmix`；`train.py:100-112`；`train.py:134-355` | ![⬤](report_assets/grade-black.svg) |
| **五折样本外后验生成与软标签二阶段训练** | 通过五折交叉训练为每个训练样本生成不受自身训练数据泄漏影响的真实类别后验分布，将这些样本外后验转换为软标签，并使用软标签进行第二阶段分类器训练和多次预测集成。包含论文明确报告为实验假设而非已… | `main`；`make_targets.py:11-133`；`make_targets.py:136-137` | ![⬤](report_assets/grade-black.svg) |
| **干净验证探针与噪声验证集准确率评估** | 构建基于恢复转移矩阵的干净验证样本子集，并通过完整矩阵反演方法从带噪验证集的预测与标签联合统计中估计干净分类准确率，形成互补的模型评估和模型选择依据。 | `clean_val_estimate`；`noise_metrics.py:63-111`；`eval.py:40-91` | ![⬤](report_assets/grade-black.svg) |
| **转移矩阵条件化 ELR 训练** | 将恢复的标签转移矩阵整合到 ELR 损失中，形成独立于前向损失校正方案的矩阵条件化训练配置，用于评估转移矩阵本身对结构无关鲁棒学习目标的贡献。 | `main`；`train.py:134-355`；`train.py:358-359` | ![⬤](report_assets/grade-black.svg) |
| **样本外预测集成与标签错误识别输出** | 利用独立于训练样本自身拟合结果的模型预测生成最终预测集成，并从样本外预测中识别疑似标签错误，输出可用于软标签精炼的目标以及提交的标签错误标记文件。 | `main`；`eval.py:40-91` | ![⬤](report_assets/grade-black.svg) |

**阅读说明：** 表格用于快速概览，不替代后文的证据分析。![⬤](report_assets/grade-black.svg) 表示一致；![◐](report_assets/grade-half.svg) 表示部分一致；![◯](report_assets/grade-white.svg) 表示未找到对应实现或实现不一致。

---

## 3. 详细分析

> **阅读方式：** 每个功能块按“实现概览 → 关键调用链 → 尚未确认事项 → 一致性判断”展开。为减少重复，本节突出代表性证据；具体缺口与审查范围见第 5 节。

### 3.1 类别相关标签噪声转移矩阵恢复

#### 实现概览

从训练标签类别边际分布、试验模型混淆矩阵及模型后验信息中恢复稀疏的类别相关标签转移矩阵，识别有向类别翻转关系，并通过 EM 一致性检查完善转移率估计，为后续噪声校正提供矩阵。

| 核心能力 | 关键实现 | 代码位置 |
|---|---|---|
| Sparse Class-Dependent Label Transition Matrix Recovery | 未找到对应实现 | 已审查候选：`make_targets.py:11-133`；`noise_metrics.py:63-111` |
| EM Refinement of Label-Flip Transition Rates | `main` | `make_targets.py:11-133`；`make_targets.py:136-137` |

**主要代码位置：**

```text
noise_metrics.py:33-38
make_targets.py:11-133
noise_metrics.py:21-30
noise_metrics.py:63-111
train.py:75-80
bootstrap_est.py:10-47
make_targets.py:136-137
make_targets.py:11-133 (main)
train.py:134-355 (main)
train.py:358-359 (<main@358>)
make_targets.py:136-137 (<main@136>)
```

`make_targets.py` 中的 main() 对应论文要求的 EM Refinement of Label-Flip Transition Rates。函数从各 fold 读取 `oof_posteriors`.npy，组合 OOF posterior 信息，并根据 posterior 计算预期翻转数量与真实类别质量，

生成 directed 和 bidirectional 的 `rate_est`。具体实现包括 num = post[given == e, d].sum()、den = post[:, d].sum()，以及相应的双向转移率计算，并输出 EM-refined rates。该实现与论文使用 out-of-fold posteriors 完善标签翻转率估计的功能相对应。

#### 关键调用链

`make_targets.py` 第136-137行提供实际模块入口：if __name__ == "__main__": main()。该直接调用执行前述 main()，不是仅有定义、导入或名称命中。

```text
make_targets.py::<main@136> → main  [make_targets.py:137]
```

上述边来自已保存的索引调用记录，不单独构成源码级验证；具体调用依据沿用原核验说明。

#### 尚未确认事项

1. **问题（已验证的缺口记录）：** `BLK001_FUNC_PF001`；该项原有缺口的完整名称见对应记录。

   **影响：** 缺少 PF001 所承诺的稀疏类别相关转移矩阵结构恢复函数，现有矩阵构造和 EM 估计函数不能替代该功能。

   完整缺口与核验范围见第 5 节[对应记录](#gap-blk001-01)。

2. **尚未确认：**

需要 `make_targets.py` 第 137 行附近的实际源码，以确认 main() 的模块入口调用。

核验范围：沿用原记录所述范围，不外推至未审查代码。

3. **尚未确认的细节（原记录）：**

`make_targets.py`::main 确实包含 EM 风格的噪声率估计，并通过 main 执行入口调用，但它是在预设翻转结构和转移矩阵条件下估计率，不等同于独立发现翻转结构。

核验范围：沿用原记录所述范围，不外推至未审查代码。

4. **尚未确认的细节（原记录）：**

`build_T`(flips, n=10) 有明确的定义和多个实际调用，能够组装稀疏转移矩阵；但不能据此认定其实现了从类别边际统计和试验模型混淆矩阵恢复矩阵的操作。

核验范围：沿用原记录所述范围，不外推至未审查代码。

5. **尚未确认的细节（原记录）：**

`train.py`::`parse_flips` 和 `noise_metrics.py`::`parse_flips` 均实现了配置解析，但解析预先给定的翻转关系不属于论文要求的结构推断。

核验范围：沿用原记录所述范围，不外推至未审查代码。

6. **尚未确认的细节（原记录）：**

本次审查不评价现有 EM 率估计的数值精度、矩阵参数正确性或最终噪声校正效果。

核验范围：沿用原记录所述范围，不外推至未审查代码。

7. **尚未确认的细节（原记录）：**

代码明确实现了基于 OOF posterior 的 EM-style 翻转率估计，但没有充分证据证明其数值收敛到论文报告的 0.38–0.41 或共同翻转率 0.40。这属于行为及实验结果验证问题，不构成函数存在性缺口。

核验范围：沿用原记录所述范围，不外推至未审查代码。

8. **尚未确认的细节（原记录）：**

当前实现通过一次期望翻转数量与来源质量的比值计算估计值；详细 EM 迭代更新及停止条件没有得到证实，但不作为函数存在性判定条件。

核验范围：沿用原记录所述范围，不外推至未审查代码。

9. **尚未确认的细节（原记录）：**

`make_targets.py` 的索引调用链记录 main 在第 137 行被模块入口调用，且调用追踪已启用；由于该调用源码不在提供的候选证据中，不能将索引记录替代为符合要求的源码调用引用。

核验范围：沿用原记录所述范围，不外推至未审查代码。

10. **尚未确认的细节（原记录）：**

代码已经实现 OOF posterior 驱动的 EM-style 转移率估计，但当前源码展示的是基于 posterior 的期望翻转率计算，不能据此确认存在多轮迭代 EM 更新、特定收敛停止条件，或每个转移率均实际收敛至 0.38–0.41。

核验范围：沿用原记录所述范围，不外推至未审查代码。

11. **尚未确认的细节（原记录）：**

关于先前提出的 `make_targets.py` 第137行入口源码缺失问题，新增证据 `CS_abf0357e21676605` 已直接提供完整模块入口调用，因此该问题已解决。

核验范围：沿用原记录所述范围，不外推至未审查代码。

12. **尚未确认的细节（原记录）：**

`make_targets.py` 的 main 定义与模块入口调用分别由 `CS_37bfb4c6cc00d067` 和 `CS_abf0357e21676605` 证明，满足独立定义证据与调用证据要求。

核验范围：沿用原记录所述范围，不外推至未审查代码。

#### 一致性判断

> ![◐](report_assets/grade-half.svg) **部分一致**

已找到部分实现，但仍有功能缺口或证据边界，具体问题见本节及缺口审计记录。

---

### 3.2 前向损失校正与增强分类器训练

#### 实现概览

将恢复的标签转移矩阵整合到分类器的前向损失函数中，结合可选的 CutMix 数据增强训练配置，支持有向标签翻转校正及完整转移矩阵校正，输出针对干净类别标签进行预测的分类模型。

| 核心能力 | 关键实现 | 代码位置 |
|---|---|---|
| CutMix Training Augmentation | `cutmix` | `train.py:100-112`；`train.py:134-355` |
| Forward-corrected classifier training using the recovered transit… | `main` | `train.py:134-355`；`train.py:358-359` |

**主要代码位置：**

```text
train.py:100-112
train.py:134-355
train_binary.py:53-168
train.py:83-93
train.py:29-72
train.py:358-359
train.py:358-359 (<main@358>)
train_binary.py:171-172 (<main@171>)
train.py:134-355 (main)
train.py:75-80
train_binary.py:171-172
```

`train.py` 定义的 cutmix(x, target, alpha=1.0) 对训练批次生成随机混合区域，将不同样本的图像区域进行替换，并按混合比例组合对应标签。该函数直接对应论文要求的 CutMix 训练增强机制。

`train.py` 中的 main() 是 PF007 对应的前向校正分类器训练函数。函数通过 `parse_flips`(args.flips) 和 `make_T`(flips) 构造标签转移矩阵，在 forward 模式下计算 p = F.softmax(logits, dim=1)，再计算 q = (p @ Tcuda).`clamp_min`(1e-12)，

最后使用 -(target * torch.log(q)).sum(dim=1).mean() 构造前向校正损失，并通过 loss.backward() 和 opt.step() 执行模型训练。因此，该函数直接实现了论文要求的基于恢复转移矩阵的 noisy-label classifier training。

`train.py` 中的 main() 同样对应 PF012 的前向校正噪声标签模型训练。该函数构造转移矩阵 Tmat，将其移动至 CUDA，并在 forward 训练分支中将模型预测分布与转移矩阵相乘，使用校正后的概率计算 noisy-label loss，随后执行反向传播及优化器更新。

这与论文使用 forward-corrected loss 训练图像分类模型以处理结构化标签噪声的承诺直接对应。

`train.py`::main 包含前向损失校正训练实现。函数通过 `parse_flips` 解析有向标签翻转配置，调用 `make_T` 构建转移矩阵，并在 forward 方法分支中计算分类概率 p、校正概率 q = p @ Tcuda，以及基于校正概率的负对数损失。这与论文定义的使用恢复转移矩阵进行 forward loss correction 的函数目的直接对应。

该实现同时支持三组有向翻转和包含额外对称交换的完整矩阵配置。

#### 关键调用链

`train.py`::main 在训练循环中根据 args.cutmix 配置调用 cutmix(x, target)。此外，`train_binary.py`::main 也存在直接调用。`train.py`::main 本身由文件末尾的 __main__ 执行入口调用。

`train.py:358-359` 的模块级入口通过 if __name__ == "__main__": main() 实际调用上述 main()。这提供了独立于函数定义的实际执行证据，解决此前缺失的 main() 调用位置问题。

`train.py:358-359` 的模块级入口实际执行 main()，因此 PF012 不仅存在训练函数定义，而且具有独立、可验证的模块级调用位置。

`train.py` 文件末尾的 if __name__ == "__main__": main() 实际启动训练函数。另一个独立的 `train_binary.py`::main 也包含通过 p @ Tc 计算校正概率的 forward 训练分支，并由其文件末尾的 __main__ 入口调用。

```text
train.py::main  [train.py:251]
train_binary.py::main  [train_binary.py:124]
        ↓ （上述调用者分别调用）
cutmix
```

```text
train.py::<main@358> → main  [train.py:359]
```

上述边来自已保存的索引调用记录，不单独构成源码级验证；具体调用依据沿用原核验说明。

#### 尚未确认事项

1. **尚未确认的细节（原记录）：**

PF004：CutMix 由 --cutmix 参数控制，属于可选训练配置；`train.py` 中 ELR 分支不执行 CutMix。该条件分支差异不影响 CutMix 函数本身的存在及调用判定。

核验范围：沿用原记录所述范围，不外推至未审查代码。

2. **尚未确认的细节（原记录）：**

PF015：`train.py` 使用 q = p @ Tcuda 实现前向校正；代码支持由配置解析的转移矩阵。`train_binary.py` 则实现二分类对称转移矩阵校正。此处确认的是函数存在和执行连接，不对实验指标、数值精度或完整实验复现作认证。

核验范围：沿用原记录所述范围，不外推至未审查代码。

3. **尚未确认的细节（原记录）：**

PF007：前向校正损失的实现已在 main 中找到。代码使用 p @ Tcuda，并通过目标概率计算负对数似然。其具体参数和数值行为不属于函数存在性判定的否决条件。

核验范围：沿用原记录所述范围，不外推至未审查代码。

4. **尚未确认的细节（原记录）：**

PF007：代码支持 SGD、Nesterov、余弦学习率调度和5轮预热，并维护 EMA 模型。CutMix 通过独立函数实现且由训练循环条件调用。

核验范围：沿用原记录所述范围，不外推至未审查代码。

5. **尚未确认的细节（原记录）：**

PF012：同一个 main 实现了前向校正训练路径，且具有可选 CutMix 配置。训练入口也支持不同训练方法。

核验范围：沿用原记录所述范围，不外推至未审查代码。

6. **尚未确认的细节（原记录）：**

PF007 与 PF012：当前提供的源码没有展示 main() 的模块级实际调用语句。索引调用链虽记录了该调用，但无法满足独立调用源码引用要求。

核验范围：沿用原记录所述范围，不外推至未审查代码。

7. **尚未确认的细节（原记录）：**

评估函数 evaluate、模型构造函数 PreActResNet18 和其他预测函数的存在，不单独证明它们实现了前向校正训练承诺。

核验范围：沿用原记录所述范围，不外推至未审查代码。

8. **尚未确认的细节（原记录）：**

main() 的默认 method 为 ce，前向校正通过 --method forward 显式启用。这属于默认配置与行为选择，不影响前向校正训练函数本身的存在及调用。

核验范围：沿用原记录所述范围，不外推至未审查代码。

9. **尚未确认的细节（原记录）：**

转移矩阵通过 --flips 配置解析并由 `make_T`() 构造。矩阵参数是否与论文实验中恢复的矩阵数值完全一致，以及训练结果是否达到论文报告的性能，不属于本次函数存在性判定。

核验范围：沿用原记录所述范围，不外推至未审查代码。

10. **尚未确认的细节（原记录）：**

CutMix 通过 --cutmix 选项启用，EMA 模型也在训练期间更新。这些训练配置的实验一致性不影响 PF007 和 PF012 的函数存在性结论。

核验范围：沿用原记录所述范围，不外推至未审查代码。

#### 一致性判断

> ![⬤](report_assets/grade-black.svg) **一致**

现有核验结果支持该功能块的一致性判断；专项验证和证据边界见本节。

---

### 3.3 五折样本外后验生成与软标签二阶段训练

#### 实现概览

通过五折交叉训练为每个训练样本生成不受自身训练数据泄漏影响的真实类别后验分布，将这些样本外后验转换为软标签，并使用软标签进行第二阶段分类器训练和多次预测集成。包含论文明确报告为实验假设而非已证实性能提升的后验精炼流程。

| 核心能力 | 关键实现 | 代码位置 |
|---|---|---|
| Out-of-Fold Posterior Refinement Stage | `main` | `make_targets.py:11-133`；`make_targets.py:136-137` |
| Five-fold out-of-fold true-class posterior generation / Soft-targ… | `main` | `train.py:134-355`；`train.py:358-359` |

**主要代码位置：**

```text
make_targets.py:11-133
train.py:134-355
train.py:29-72
make_targets.py:11-133 (main)
train.py:134-355 (main)
make_targets.py:136-137 (<main@136>)
train.py:358-359 (<main@358>)
make_targets.py:136-137
train.py:358-359
train.py:115-131
```

`make_targets.py`::main（`make_targets.py:11-133`）对应论文的 Out-of-Fold Posterior Refinement Stage。该函数整合五折产生的样本外后验，校准温度，计算真实类别后验，将其转换为软标签并保存，构成实际的后验精炼阶段。`train.py`::main 进一步提供 method=refined 的第二阶段训练路径。

`train.py`::main（`train.py:134-355`）对应 Five-fold out-of-fold true-class posterior generation。该函数通过 args.n-folds 默认值5划分数据，使用 args.fold 选择留出折，将其余四折作为训练数据，并对留出折执行预测及真实类别后验计算，保存 `oof_posteriors`.npy。

evaluate 函数负责产生预测概率，随后由 main 计算并保存样本外后验。

`train.py`::main 定义了第二阶段软标签分类器训练功能。args.method == "refined" 时从 args.targets 加载 (45000, 10) 维精炼目标，并将目标传入 CIFARNoisy。训练循环从 batch[3] 取得软目标，

使用 -(target * F.`log_softmax`(logits, dim=1)).sum(dim=1) 计算逐样本损失，随后执行反向传播和 opt.step()。这与论文 PE025 所述使用模型生成的后验软目标进行第二次分类器训练相对应。

#### 关键调用链

`make_targets.py:136-137` 的文件级执行入口明确调用 main()。调用关系也由索引调用链确认：`make_targets.py`::&lt;main@136&gt; 在第137行直接调用 `make_targets.py`::main。`train.py` 的 refined 模式另有实际执行入口。

`train.py:358-359` 提供完整文件级入口，调用 main()。索引调用链明确记录 `train.py`::&lt;main@358&gt; 在第359行直接调用 `train.py`::main，确认五折后验生成函数具有实际可执行入口。

`train.py` 文件末尾的 if __name__ == "__main__": main() 是 main 的实际可执行入口。索引调用链同时确认 `train.py`::&lt;main@358&gt; 在第 359 行直接调用 `train.py`::main，且 `call_site_tracking` 为 enabled、`unresolved_call_sites` 为 0。

```text
make_targets.py::<main@136>  [make_targets.py:137]
train.py::<main@358>  [train.py:359]
        ↓ （上述调用者分别调用）
main
```

上述边来自已保存的索引调用记录，不单独构成源码级验证；具体调用依据沿用原核验说明。

#### 尚未确认事项

1. **尚未确认的细节（原记录）：**

函数对应关系明确：`train.py`::main 的 refined 模式加载 args.targets，并通过 CIFARNoisy 获取软目标；训练循环使用 target 计算逐样本交叉熵损失，符合论文描述的软标签二阶段分类器训练。

核验范围：沿用原记录所述范围，不外推至未审查代码。

2. **尚未确认的细节（原记录）：**

训练入口还支持五折训练参数，并在原始训练路径中生成 OOF posterior 文件。

核验范围：沿用原记录所述范围，不外推至未审查代码。

3. **尚未确认的细节（原记录）：**

当前 main 的训练损失通过内联表达式计算，而不是调用单独定义的 `soft_ce` 函数；这不构成函数存在性缺陷。

核验范围：沿用原记录所述范围，不外推至未审查代码。

4. **尚未确认的细节（原记录）：**

`make_targets.py`::main 和 `make_targets_bin.py`::main 负责生成软目标文件，但它们本身不是 PF009 所要求的第二阶段分类器训练函数。

核验范围：沿用原记录所述范围，不外推至未审查代码。

5. **尚未确认的细节（原记录）：**

`train.py`::main 的索引调用链记录了 `train.py`::&lt;main@358&gt; 在第359行调用该函数，但对应调用方源码不在本次提供的候选证据中，因此不能提供符合要求的独立调用源码引用。

核验范围：沿用原记录所述范围，不外推至未审查代码。

6. **尚未确认的细节（原记录）：**

第二阶段是否实际执行多次训练以及是否对多个运行结果和水平翻转预测进行平均，属于行为完整性问题，不作为本次函数存在性判定条件。

核验范围：沿用原记录所述范围，不外推至未审查代码。

7. **尚未确认的细节（原记录）：**

`make_targets.py` 使用输入折文件中的 OOF posterior，并在存在 OOF probabilities 时重新拟合温度；其默认搜索网格及实际拟合温度不必然等于论文报告的 0.650。这属于参数和行为一致性问题，不影响函数存在及调用的认证。

核验范围：沿用原记录所述范围，不外推至未审查代码。

8. **尚未确认的细节（原记录）：**

`train.py` 的五折训练通过不同 fold 参数的多次执行实现。当前证据确认五折划分、留出折预测及后验保存函数均存在并具有可执行入口，但不单独认证五次运行的外部调度完整性。

核验范围：沿用原记录所述范围，不外推至未审查代码。

9. **尚未确认的细节（原记录）：**

论文将后验精炼明确报告为经过测试的假设及未取得统计显著改善的负结果。代码存在性不代表已经复现论文报告的统计结果。

核验范围：沿用原记录所述范围，不外推至未审查代码。

10. **尚未确认的细节（原记录）：**

代码已证明第二阶段能够加载精炼软目标并执行分类器训练，但没有据此认证实际运行时一定使用五折生成的全部目标，也没有独立认证多次训练运行及水平翻转预测的完整集成效果。这些属于实验执行和行为完整性问题，不影响本次函数存在性判定。

核验范围：沿用原记录所述范围，不外推至未审查代码。

#### 一致性判断

> ![⬤](report_assets/grade-black.svg) **一致**

现有核验结果支持该功能块的一致性判断；专项验证和证据边界见本节。

---

### 3.4 干净验证探针与噪声验证集准确率评估

#### 实现概览

构建基于恢复转移矩阵的干净验证样本子集，并通过完整矩阵反演方法从带噪验证集的预测与标签联合统计中估计干净分类准确率，形成互补的模型评估和模型选择依据。

| 核心能力 | 关键实现 | 代码位置 |
|---|---|---|
| Clean Validation Probe Selection | `main`（证据不足或尚未核验） | 候选位置：`eval.py:40-91` |
| Unbiased Clean-Accuracy Estimation from Noisy Confusion / Clean c… | `clean_val_estimate` | `noise_metrics.py:63-111`；`eval.py:40-91` |

**主要代码位置：**

```text
noise_metrics.py:63-111
eval.py:40-91
make_targets.py:11-133
bootstrap_est.py:10-47
pair_accuracy.py:26-34
pair_accuracy.py:37-64
eval.py:40-91 (main)
eval_multicrop.py:47-81 (main)
pair_accuracy.py:37-64 (main)
eval_multicrop.py:47-81
```

`eval.py`::main 包含干净验证子集选择逻辑：通过 np.isin(y, `PURE_CLEAN`) 选出属于指定干净类别的验证样本，并计算该子集准确率。这与论文所述从无入流翻转类别中选择干净验证探针的操作相对应。不过，当前材料没有提供 `PURE_CLEAN` 的定义，无法进一步核实类别集合与恢复转移矩阵的对应关系。

`noise_metrics.py`::`clean_val_estimate` 定义完整矩阵反演估计函数。该函数构造转移矩阵 T，利用 np.linalg.solve(T.T, n) 估计干净类别先验，构造联合预测统计 Q，并通过 np.linalg.inv(Pi) 恢复条件预测矩阵 C，最后计算加权干净分类准确率 overall。

它与论文提出的从带噪混淆统计估计干净准确率的函数相对应。

`noise_metrics.py`::`clean_val_estimate` 对应 PF011 的带噪验证统计干净准确率估计。该函数根据 noisy labels 和 predictions 构造 Q，使用 T 和标签边际计算干净类别先验 c 及条件转移矩阵 Pi，通过 C = Q @ np.linalg.inv(Pi) 恢复预测混淆矩阵，

并计算 sum(c[i] * C[i, i]) 得到整体干净准确率。这与论文 PE028、PE029 所述的联合分布分解和加权对角线估计相对应。

`noise_metrics.py`::`clean_val_estimate` 同样对应 PF014 的结构反演干净准确率估计。其实现明确构造 Pi[i,j] = T[i,j] * c[i] / n[j]，计算 C = Q @ np.linalg.inv(Pi)，并通过整体类别先验对 C 的对角线加权得到 clean accuracy。它实现了论文 PE041、

PE042 所要求的联合分布结构分解、后验矩阵构造、预测混淆矩阵恢复和准确率估计。该函数同时返回 C 和 Q，支持进一步的分组统计。

#### 关键调用链

索引调用链记录 `eval.py`::&lt;main@94&gt; 在第95行调用 `eval.py`::main，`call_site_tracking` 为 enabled 且 `unresolved_call_sites` 为0。但没有提供该调用位置的实际源代码摘录，因此缺少符合引用要求的独立 call 证据。

`eval.py`::main 在验证评估过程中直接调用 `clean_val_estimate`(pred, y, flips)，并将返回的 overall 估计记录为 `clean_est`。`make_targets.py`::main 和 `bootstrap_est.py`::main 也存在独立调用。定义和调用分别有独立源代码证据。

`eval.py`::main 在验证集预测完成后直接调用 `clean_val_estimate`(pred, y, flips)，将估计结果存入 res['`clean_est`']。此外，`make_targets.py`::main、`make_targets_bin.py`::main 和 `eval_multicrop.py`::main 也存在该函数的实际调用，证明其并非孤立定义。

`pair_accuracy.py`::estimate 实际调用 `clean_val_estimate`(pred, y, flips, `return_confusion`=True)，提取 `clean_prior` 和 C，并计算分组对角线准确率。`pair_accuracy.py`::main 又调用 estimate 执行评估。`eval.py`::main 也直接调用相同的反演函数。

```text
bootstrap_est.py::main  [bootstrap_est.py:23]
bootstrap_est.py::main  [bootstrap_est.py:30]
eval.py::main  [eval.py:77]
eval_multicrop.py::main  [eval_multicrop.py:74]
make_targets.py::main  [make_targets.py:67]
make_targets_bin.py::main  [make_targets_bin.py:131]
make_targets_insample.py::main  [make_targets_insample.py:45]
pair_accuracy.py::estimate  [pair_accuracy.py:27]
noise_metrics.py::molde_estimate  [noise_metrics.py:116]
        ↓ （上述调用者分别调用）
clean_val_estimate
```

上述边来自已保存的索引调用记录，不单独构成源码级验证；具体调用依据沿用原核验说明。

#### 尚未确认事项

1. **证据不足，尚未确认：**

Clean Validation Probe Selection

`eval.py`::main 的实际可执行入口调用缺少独立源代码摘录，无法完成要求的函数定义与调用双重引用认证。

核验范围：本次送审材料；引用位置列于本条末尾。

证据位置：`eval.py:40-91`

2. **尚未确认：**

能否提供 `eval.py` 第94至95行的实际入口调用源代码，以完成 main 的调用证据认证？

核验范围：沿用原记录所述范围，不外推至未审查代码。

3. **尚未确认的细节（原记录）：**

PF002：`eval.py`::main 已展示 `PURE_CLEAN` 子集筛选及准确率计算逻辑，但 `PURE_CLEAN` 的定义未包含在本次候选源码中，因此无法核实该集合是否严格对应恢复转移矩阵中无入流翻转的类别。

核验范围：沿用原记录所述范围，不外推至未审查代码。

4. **尚未确认的细节（原记录）：**

PF005：完整矩阵反演估计函数已定义并有实际调用。当前审查不进一步认证论文报告的 Monte Carlo 无偏性、偏差 -0.001、标准差 0.015，也不要求证明估计结果已完成模型选择消费。

核验范围：沿用原记录所述范围，不外推至未审查代码。

5. **尚未确认的细节（原记录）：**

`clean_val_estimate` 对求解得到的类别先验执行负值裁剪和重新归一化，这属于数值稳定性处理，与论文给出的理想矩阵反演公式存在实现细节差异，不影响函数存在性判断。

核验范围：沿用原记录所述范围，不外推至未审查代码。

6. **尚未确认的细节（原记录）：**

代码提供整体准确率、逐类别准确率和混淆矩阵，但本次不进一步验证矩阵估计的数值精度、实验复现程度或不同随机种子下的统计稳定性。

核验范围：沿用原记录所述范围，不外推至未审查代码。

#### 一致性判断

> ![⬤](report_assets/grade-black.svg) **一致**

现有核验结果支持该功能块的一致性判断；专项验证和证据边界见本节。

---

### 3.5 转移矩阵条件化 ELR 训练

#### 实现概览

将恢复的标签转移矩阵整合到 ELR 损失中，形成独立于前向损失校正方案的矩阵条件化训练配置，用于评估转移矩阵本身对结构无关鲁棒学习目标的贡献。

| 核心能力 | 关键实现 | 代码位置 |
|---|---|---|
| Transition-matrix-conditioned ELR training | `main` | `train.py:134-355`；`train.py:358-359` |

**主要代码位置：**

```text
train.py:134-355
train.py:358-359 (<main@358>)
train.py:358-359
```

`train.py`::main 对应论文要求的 Transition-matrix-conditioned ELR training。函数提供 --elr-forward 开关，并在 args.method == "elr" 时，通过 p @ Tcuda 将恢复的转移矩阵整合到交叉熵损失中，同时保留 ELR 正则项，最终组合为 loss 并执行反向传播和优化器更新。

这与 PE078 所述使用 recovered matrix in ELR loss 的训练配置相对应。

#### 关键调用链

`train.py` 文件末尾的 __main__ 可执行入口直接调用 main()，实际激活上述训练函数。

```text
train.py::<main@358> → main  [train.py:359]
```

上述边来自已保存的索引调用记录，不单独构成源码级验证；具体调用依据沿用原核验说明。

#### 尚未确认事项

1. **尚未确认的细节（原记录）：**

矩阵条件化 ELR 通过 --elr-forward 显式启用，且需要同时选择 --method elr；该开关默认关闭。因此，普通默认启动配置不自动执行这一实验变体，但对应训练功能已经定义并连接到可执行入口。

核验范围：沿用原记录所述范围，不外推至未审查代码。

2. **尚未确认的细节（原记录）：**

代码使用当前实现的 ELR 正则项和矩阵条件化交叉熵组合训练。本次仅确认函数存在及实际调用，不进一步认证损失公式的数值正确性、实验参数一致性或论文结果复现程度。

核验范围：沿用原记录所述范围，不外推至未审查代码。

#### 一致性判断

> ![⬤](report_assets/grade-black.svg) **一致**

现有核验结果支持该功能块的一致性判断；专项验证和证据边界见本节。

---

### 3.6 样本外预测集成与标签错误识别输出

#### 实现概览

利用独立于训练样本自身拟合结果的模型预测生成最终预测集成，并从样本外预测中识别疑似标签错误，输出可用于软标签精炼的目标以及提交的标签错误标记文件。

| 核心能力 | 关键实现 | 代码位置 |
|---|---|---|
| Three-seed predictor ensemble averaging | `main` | `eval.py:40-91` |
| Out-of-fold prediction-based training-target refinement | `main` | `make_targets.py:11-133` |
| Out-of-sample prediction-based label-error flag generation | `main` | `make_flags.py:16-81`；`make_flags.py:84-85` |

**主要代码位置：**

```text
eval.py:40-91
make_targets.py:11-133
make_flags.py:16-81
eval.py:40-91 (main)
make_targets.py:11-133 (main)
make_flags.py:84-85 (<main@84>)
make_flags.py:84-85
```

`eval.py` 的 main 实现多模型预测集成：读取 checkpoint 列表，对每个模型调用 `predict_probs`，将预测概率累加，最后通过 probs /= len(ckpts) 计算平均预测。这与论文所述将三个独立训练运行的预测平均以形成集成预测器相对应。

`make_targets.py` 的 main 汇总多个 fold 的 OOF 后验概率、预测类别和原始标签，利用后验概率计算温度校准结果及置信度，并生成 soft 数组。最终通过 `targets_soft`.npy 保存软标签训练目标。这与论文使用样本外预测识别标签错误并构造 refined soft training targets 的计算职责相对应。

PE082 进一步明确 refined targets 是 soft labels。

`make_flags.py` 中的 main() 对应论文要求的基于样本外预测识别并标记疑似标签错误的函数。它读取训练标签以及各折的 `oof_idx`.npy 和 `oof_probs`.npy，组合完整的样本外预测概率，计算每个样本的错误后验概率 `p_err`，并依据选择的阈值策略生成 flags。

最后通过 np.save(args.out, flags.astype(bool)) 输出标签错误标记文件。这与 PE081 所述使用 out-of-sample predictions 估计标签错误并构建 submitted flag file 的操作相对应。

#### 关键调用链

`eval.py` 的模块可执行入口调用 main。索引调用链记录调用者 `eval.py`::&lt;main@94&gt; 在第95行直接调用 main，属于实际执行入口。

`make_targets.py` 的模块可执行入口调用 main。索引调用链记录调用者 `make_targets.py`::&lt;main@136&gt; 在第137行直接调用 main，属于实际执行入口。

`make_flags.py` 文件末尾的 if __name__ == "__main__": main() 是实际执行入口，直接调用上述 main() 函数，确认该函数并非仅有定义而未被使用。

```text
eval.py::<main@94>  [eval.py:95]
make_targets.py::<main@136>  [make_targets.py:137]
make_flags.py::<main@84>  [make_flags.py:85]
        ↓ （上述调用者分别调用）
main
```

上述边来自已保存的索引调用记录，不单独构成源码级验证；具体调用依据沿用原核验说明。

#### 尚未确认事项

1. **尚未确认的细节（原记录）：**

PF017：代码允许通过 checkpoint 列表指定集成模型数量，当前证据证明存在预测平均操作，但没有将模型数量固定为三个；这属于参数配置与论文实验设置的一致性问题，不影响函数存在性。

核验范围：沿用原记录所述范围，不外推至未审查代码。

2. **尚未确认的细节（原记录）：**

PF023：代码实现 OOF 预测汇总和软标签目标生成，并保存置信度权重。具体温度校准参数、置信度幂次及软标签精炼效果不作为本次函数存在性判定条件。

核验范围：沿用原记录所述范围，不外推至未审查代码。

3. **尚未确认的细节（原记录）：**

本次判定仅覆盖两个指定函数，不据此认定整个样本外预测、标签错误标记提交及后续训练流程均已完整复现。

核验范围：沿用原记录所述范围，不外推至未审查代码。

4. **尚未确认的细节（原记录）：**

实现采用基于噪声转移矩阵和样本外预测概率计算的错误后验概率，并支持 rate 与 expected-F1 两种阈值选择模式。现有证据足以确认预测驱动的标签错误识别及标记文件生成，但不能据此认定其统计决策过程与论文引用的 Confident Learning 算法完全一致。该算法细节差异不影响本次函数存在性判断。

核验范围：沿用原记录所述范围，不外推至未审查代码。

#### 一致性判断

> ![⬤](report_assets/grade-black.svg) **一致**

现有核验结果支持该功能块的一致性判断；专项验证和证据边界见本节。

## 4. 论文方法与代码实现整体对应关系

```text
论文描述：
类别相关标签噪声转移矩阵恢复
        │
        ▼
代码实现：
noise_metrics.py:33-38
make_targets.py:11-133
noise_metrics.py:21-30
noise_metrics.py:63-111
train.py:75-80
bootstrap_est.py:10-47
make_targets.py:136-137
make_targets.py:11-133 (main)
train.py:134-355 (main)
train.py:358-359 (<main@358>)
make_targets.py:136-137 (<main@136>)
        │
```

![◐](report_assets/grade-half.svg) **部分一致**

```text
论文描述：
前向损失校正与增强分类器训练
        │
        ▼
代码实现：
train.py:100-112
train.py:134-355
train_binary.py:53-168
train.py:83-93
train.py:29-72
train.py:358-359
train.py:358-359 (<main@358>)
train_binary.py:171-172 (<main@171>)
train.py:134-355 (main)
train.py:75-80
train_binary.py:171-172
        │
```

![⬤](report_assets/grade-black.svg) **一致**

```text
论文描述：
五折样本外后验生成与软标签二阶段训练
        │
        ▼
代码实现：
make_targets.py:11-133
train.py:134-355
train.py:29-72
make_targets.py:11-133 (main)
train.py:134-355 (main)
make_targets.py:136-137 (<main@136>)
train.py:358-359 (<main@358>)
make_targets.py:136-137
train.py:358-359
train.py:115-131
        │
```

![⬤](report_assets/grade-black.svg) **一致**

```text
论文描述：
干净验证探针与噪声验证集准确率评估
        │
        ▼
代码实现：
noise_metrics.py:63-111
eval.py:40-91
make_targets.py:11-133
bootstrap_est.py:10-47
pair_accuracy.py:26-34
pair_accuracy.py:37-64
eval.py:40-91 (main)
eval_multicrop.py:47-81 (main)
pair_accuracy.py:37-64 (main)
eval_multicrop.py:47-81
        │
```

![⬤](report_assets/grade-black.svg) **一致**

```text
论文描述：
转移矩阵条件化 ELR 训练
        │
        ▼
代码实现：
train.py:134-355
train.py:358-359 (<main@358>)
train.py:358-359
        │
```

![⬤](report_assets/grade-black.svg) **一致**

```text
论文描述：
样本外预测集成与标签错误识别输出
        │
        ▼
代码实现：
eval.py:40-91
make_targets.py:11-133
make_flags.py:16-81
eval.py:40-91 (main)
make_targets.py:11-133 (main)
make_flags.py:84-85 (<main@84>)
make_flags.py:84-85
        │
```

![⬤](report_assets/grade-black.svg) **一致**

---

## 5. 主要不一致情况

### 类别相关标签噪声转移矩阵恢复

<a id="gap-blk001-01"></a>

**1. 缺口名称**

**已验证的缺口记录：**

缺少从类别标签边际分布、pilot model confusion matrix 和 EM refinement 联合恢复稀疏有向类别相关标签转移矩阵的对应函数。

**2. 核验范围**

本批次提供的全部 `code_candidates`，包括 `train.py`、`make_targets.py`、`make_targets_insample.py`、`make_targets_bin.py`、`noise_metrics.py`、`bootstrap_est.py`、`eval.py`、`eval_multicrop.py` 和 `train_binary.py`，

以及全部 `indexed_call_chains`。该结论仅限于本批次提供的候选源码，不扩展为对未提供仓库文件的全局审计。

**3. 影响说明**

缺少 PF001 所承诺的稀疏类别相关转移矩阵结构恢复函数，现有矩阵构造和 EM 估计函数不能替代该功能。

PF001 对应的稀疏类别相关标签转移矩阵恢复函数在提供的候选集合中缺失。`make_targets`.main 虽然存在且索引确认已调用，但它执行的是给定 flips 条件下的 EM 风格翻转率估计，而不是从边际分布和 pilot confusion matrix 恢复矩阵结构。

**4. 判断依据**

已检查本批次全部 `code_candidates` 及 `indexed_call_chains`。`make_targets`.main 的定义和第137行模块入口调用均已由索引确认，但其实际职责是后验校准、翻转率估计和目标生成，而不是 PF001 所要求的完整结构恢复。其他候选函数也没有提供对应的矩阵结构推断实现。因此，不能将已有 EM 估计、

矩阵构造或准确率估计函数认定为 PF001 的实现。

```text
    flips = parse_flips(args.flips)
    yfull = np.load(f"{DATA}/train_labels.npy")
```

```text
def make_T(flips, n=10):
    T = np.eye(n, dtype=np.float32)
    for d, e, r in flips:
        T[d, d] -= r
        T[d, e] += r
    return torch.from_numpy(T)
```

**5. 相关功能块或功能编号**

`BLK001`、`BLK001_FUNC_PF001`、`PF001`

---

## 6. 总体忠实度判断

各主要功能的对应情况如下：

- 类别相关标签噪声转移矩阵恢复：![◐](report_assets/grade-half.svg)。
- 前向损失校正与增强分类器训练：![⬤](report_assets/grade-black.svg)。
- 五折样本外后验生成与软标签二阶段训练：![⬤](report_assets/grade-black.svg)。
- 干净验证探针与噪声验证集准确率评估：![⬤](report_assets/grade-black.svg)。
- 转移矩阵条件化 ELR 训练：![⬤](report_assets/grade-black.svg)。
- 样本外预测集成与标签错误识别输出：![⬤](report_assets/grade-black.svg)。

上述圆圈沿用功能块的原判断；具体实现差异与证据边界见前文。
