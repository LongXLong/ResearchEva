# 论文有效性评估报告

结论：验证设计存在缺项。

评估基准为系统依据研究idea与两层长期记忆生成的实验方案。
本报告评估验证设计及论文记载的证据覆盖，实测效果依据实际结果判断。

[研究idea](idea.json)｜[系统实验方案](plan.json)｜[作者实验](author_experiments.json)

## G001 结构感知前向校正与基线方法的干净准确率对比

在CIFAR-10合成类别相关噪声下，比较所提出的前向校正方法（结合恢复的转移矩阵）与标准交叉熵训练、结构无关的ELR方法在干净验证子集上的准确率，验证核心主张3和9。

覆盖结论：充分覆盖

对应作者实验：R003 前向校正与CutMix的主进展比较；R006 ELR基线及其与前向校正的结合

### 主张一致性

满足：系统实验验证前向校正优于交叉熵和ELR，以及前向校正+ELR优于ELR；作者实验R003和R006分别报告了前向校正与交叉熵、ELR的干净子集准确率对比，以及ELR+前向校正的提升，覆盖了核心主张。

作者依据（p001_00014）：Forward loss correction with the directed flips raises accuracy on a 1,868-image clean validation subset from 0.852 (plain cross-entropy) to 0.956, and adding CutMix takes it to 0.968 — a +11.6 point paired gain (McNemar p < 10−53) and +5.1 points over a budget-matched ELR baseline (p = 3×10−19).

作者依据（p005_00179）：Against plain cross-entropy the gain is +11.6 points with only 12 images lost and 229 gained (p = 3.6 × 10−53). Against ELR — the strongest structure-agnostic baseline we could build under the same budget — the three-seed pipeline gains +6.2 points (120 lost, 4 gained, p = 9.1 × 10−31).

作者依据（p001_00014）：Handing the same recovered matrix to ELR improves it by 4.2 points (p < 10−15), locating the gain in the structure rather than in the training recipe.

作者依据（p008_00251）：What the comparison does establish is that, with a single 100-epoch run, recovering
the structure buys more accuracy than a state-of-the-art structure-agnostic regulariser. We also run
ELR with the recovered matrix in its loss, to separate the contribution of the transition matrix from
that of our training recipe. Given T, ELR improves from 0.917 to 0.959 on the clean subset (+4.2
points, p = 3.5 × 10−16), so the transition matrix helps even inside a structure-agnostic objective.
It still trails forward correction with CutMix by 0.9 points (p = 0.036) and the three-seed pipeline
by 2.0 points,

作者依据（p008_00251）：Given T, ELR improves from 0.917 to 0.959 on the clean subset (+4.2 points, p = 3.5 × 10−16), so the transition matrix helps even inside a structure-agnostic objective.

系统依据（G001）：在CIFAR-10合成类别相关噪声下，比较所提出的前向校正方法（结合恢复的转移矩阵）与标准交叉熵训练、结构无关的ELR方法在干净验证子集上的准确率，验证核心主张3和9。

系统依据（G001）：前向校正的干净子集准确率显著高于标准交叉熵（p<0.05），且高于ELR。

系统依据（G001）：前向校正+ELR的准确率高于单独ELR，表明结构信息带来增益。

### 研究目标一致性

满足：两者均针对在固定预算下比较结构感知前向校正与结构无关基线（交叉熵、ELR）的干净准确率，验证目标一致。

作者依据（p005_00178）：Table 1 summarises the results. Plain cross-entropy reaches 0.852 on the clean subset and the budget-matched ELR baseline reaches 0.917. Strong augmentation alone — CutMix on top of plain cross-entropy — reaches 0.923, so most of the gap to the corrected models cannot be attributed to augmentation. Forward correction with only the three marginal-visible pairs improves the clean subset to 0.956; adding CutMix gives 0.968, and using the full matrix on all 45,000 images gives 0.971.

作者依据（p008_00251）：We also run ELR with the recovered matrix in its loss, to separate the contribution of the transition matrix from that of our training recipe.

系统依据（G001）：在CIFAR-10合成类别相关噪声下，比较所提出的前向校正方法（结合恢复的转移矩阵）与标准交叉熵训练、结构无关的ELR方法在干净验证子集上的准确率，验证核心主张3和9。

### 实验因素一致性

满足：数据集（CIFAR-10合成类别相关噪声）、任务设置（PreActResNet-18，100轮，相同训练配方）、指标（干净子集准确率）和对照（交叉熵、ELR、前向校正+ELR）均对应；系统实验要求5种子，作者实验部分使用多种子（如三种子流程），种子数差异按合理对应处理。

作者依据（p005_00177）：All models share the backbone, the augmentation recipe and the 100-epoch budget. We report two numbers: (i) clean-subset accuracy on the 1,868 validation images whose given labels are uncorrupted under the recovered model — a clean measurement that assumes only that no undetected flip enters {2, 4, 6, 8, 9}; (ii) the structure-inversion estimate over all 5,000 noisy validation images. Noisy-label agreement is never used for selection.

作者依据（p004_00150）：We combine it with standard CIFAR training: SGD with Nesterov momentum, cosine schedule with 5-epoch warmup, RandAugment (Cubuk et al., 2020), CutMix (Yun et al., 2019), weight decay 5×10−4, and an exponential moving average of the weights used at evaluation.

作者依据（p005_00179）：Because every model is evaluated on the same 1,868 images, we test paired differences with McNemar’s test.

作者依据（p008_00251）：Sample-selection and regularisation methods such as ELR (Liu et al., 2020),
Co-teaching (Han et al., 2018) and DivideMix (Li et al., 2020) are structure-agnostic; we implement
ELR under an identical backbone, augmentation and 100-epoch budget and measure a 6.2-point
deficit against the structure-aware pipeline. That number must be read as a statement about the
fixed-budget regime, not about ELR’s asymptotics: ELR’s published recipe uses 300 epochs, and at
100 epochs our run is still improving steeply at the end of its cosine schedule (0.87 →0.92 over the
last 20 epochs). What the comparison do

作者依据（p008_00251）：Given T, ELR improves from 0.917 to 0.959 on the clean subset (+4.2 points, p = 3.5 × 10−16), so the transition matrix helps even inside a structure-agnostic objective. It still trails forward correction with CutMix by 0.9 points (p = 0.036) and the three-seed pipeline by 2.0 points, and its cat/dog estimate is 0.62, below the 0.77–0.83 of the CutMix models (intervals overlap, so we read this as suggestive).

系统依据（G001）：CIFAR-10（合成类别相关噪声，包含三个有向翻转和对称猫狗翻转）

系统依据（G001）：图像分类，45,000张训练图像，固定PreActResNet-18骨干，无预训练，训练100轮，使用SGD with Nesterov momentum、余弦学习率调度（5轮热身）、RandAugment、CutMix、权重衰减5e-4，评估时使用权重的指数移动平均。

系统依据（G001）：干净验证子集准确率（类别{2,4,6,8,9}）

系统依据（G001）：标准交叉熵训练（相同训练配方）

系统依据（G001）：ELR（结构无关鲁棒方法，相同骨干和预算）

系统依据（G001）：前向校正+ELR（将恢复的转移矩阵提供给ELR）

### 实验流程一致性

满足：作者实验覆盖了训练多种模型（交叉熵、ELR、前向校正、前向校正+ELR）并在干净子集上评估和进行配对统计检验的关键步骤；系统实验要求的5种子配对t检验，作者使用McNemar检验且部分条件种子数较少，但核心对比步骤等效。

作者依据（p005_00178）：Plain cross-entropy reaches 0.852 on the clean subset and the budget-matched ELR baseline reaches 0.917. Strong augmentation alone — CutMix on top of plain cross-entropy — reaches 0.923, so most of the gap to the corrected models cannot be attributed to augmentation. Forward correction with only the three marginal-visible pairs improves the clean subset to 0.956; adding CutMix gives 0.968, and using the full matrix on all 45,000 images gives 0.971.

作者依据（p005_00179）：Against plain cross-entropy the gain is +11.6 points with only 12 images lost and 229 gained (p = 3.6 × 10−53). Against ELR — the strongest structure-agnostic baseline we could build under the same budget — the three-seed pipeline gains +6.2 points (120 lost, 4 gained, p = 9.1 × 10−31).

作者依据（p005_00179）：The single-model refinement gain over forward correction is +0.6 points (14 lost, 25 gained, p = 0.11) and is not resolved; seed ensembling on top of it adds +0.5 (p = 0.049, borderline). Holding ensembling fixed settles the question: a three-seed forward+CutMix ensemble reaches 0.9743 against SCoRE’s 0.9786 (+0.43, p = 0.13), so the refinement increment does not survive a matched comparison.

作者依据（p008_00251）：We also run ELR with the recovered matrix in its loss, to separate the contribution of the transition matrix from that of our training recipe. Given T, ELR improves from 0.917 to 0.959 on the clean subset (+4.2 points, p = 3.5 × 10−16), so the transition matrix helps even inside a structure-agnostic objective.

系统依据（G001）：在CIFAR-10上按恢复的转移矩阵生成类别相关噪声标签，训练集45,000张，验证集5,000张（含噪）。

系统依据（G001）：分别训练标准交叉熵、ELR、前向校正、前向校正+ELR四种模型，每种5个种子，固定100轮预算。

系统依据（G001）：在干净验证子集（给定标签属于{2,4,6,8,9}的样本）上评估准确率，同时计算无偏估计器估计的干净准确率。

系统依据（G001）：对前向校正与标准交叉熵、ELR进行配对t检验（5个种子），报告p值和效应量。

## G002 前向校正与CutMix的组件消融及交互分析

通过消融实验验证前向校正和CutMix增强各自的贡献以及两者结合的效果，检验主张4。

覆盖结论：充分覆盖

对应作者实验：R005 矩阵与增强的3×2消融实验

### 主张一致性

满足：系统实验验证前向校正与CutMix的贡献及结合效果；作者实验R005通过3×2消融直接比较了有无前向校正和有无CutMix的干净子集准确率，并报告了配对差异，覆盖了核心主张。

作者依据（p007_00234）：The matrix survives strong augmentation. On its own, CutMix lifts plain cross-entropy by +7.2 points (p = 4×10−20), from 0.852 to 0.923, which is a large effect — the same failure, memorising corrupted labels, is being suppressed two different ways. But the matrix is still worth +4.4 points on top of CutMix (0.923 →0.968, 99 vs. 16 discordant images, p = 9 × 10−16), and +4.3 in a seed-matched two-seed ensemble comparison (0.929 vs. 0.972, p = 6 × 10−18).

作者依据（p007_00235）：Comparing the two corrected rows, adding cat↔dog to the matrix is worth +0.3 points with CutMix (p = 0.41) and −0.5 without it (p = 0.32): in neither condition is it measurably better, and the point estimates do not share a sign.

作者依据（p007_00234）：On its own, CutMix lifts plain cross-entropy by +7.2 points (p = 4×10−20), from 0.852 to 0.923, which is a large effect — the same failure, memorising corrupted labels, is being suppressed two different ways. But the matrix is still worth +4.4 points on top of CutMix (0.923 →0.968, 99 vs. 16 discordant images, p = 9 × 10−16), and +4.3 in a seed-matched two-seed ensemble comparison (0.929 vs. 0.972, p = 6 × 10−18). CutMix in turn is worth only +1.2 on top of correction (p = 0.010).

系统依据（G002）：通过消融实验验证前向校正和CutMix增强各自的贡献以及两者结合的效果，检验主张4。

系统依据（G002）：前向校正和CutMix均能单独提升准确率，但结合后提升最大。

系统依据（G002）：交互效应显著但非完全重叠，表明两者部分互补。

### 研究目标一致性

满足：两者均旨在探究前向校正与CutMix增强是否重叠及结合效果，验证目标一致。

作者依据（p007_00233）：in the absence of strong augmentation would be a curiosity, not a method. Second, should the
symmetric pair be corrected with the matrix we recovered, or left alone? We therefore cross three
matrix conditions (no correction, the three directed pairs, the full T including cat↔dog) with the
presence of CutMix, at otherwise identical recipes (Tables 2 and 3).

系统依据（G002）：通过消融实验验证前向校正和CutMix增强各自的贡献以及两者结合的效果，检验主张4。

### 实验因素一致性

满足：数据集、任务设置、指标（干净子集准确率）和对照条件（无校正、仅有向校正、完整校正，有无CutMix）均对应；系统实验要求5种子，作者实验使用种子0单次运行，种子数差异按合理对应处理。

作者依据（p007_00228）：Table 2: The 3 × 2 ablation on the 1,868-image clean validation subset (seed 0; each cell a separate 100-epoch run). The effect rows are paired McNemar differences computed column-wise for the correction and row-wise for CutMix.

作者依据（p007_00232）：Table 3: The symmetric-pair half of the grid of Table 2: adding the cat↔dog exchange to the
transition matrix does not help in either augmentation condition.

系统依据（G002）：CIFAR-10（合成类别相关噪声）

系统依据（G002）：同主实验1的训练设置，仅改变是否使用前向校正和是否使用CutMix。

系统依据（G002）：干净验证子集准确率

系统依据（G002）：仅交叉熵（无CutMix）

系统依据（G002）：仅交叉熵+CutMix

系统依据（G002）：仅前向校正（无CutMix）

系统依据（G002）：前向校正+CutMix（完整方法）

### 实验流程一致性

满足：作者实验训练了六个变体（三种矩阵条件×两种增强条件），在干净子集上评估并计算配对McNemar差异，覆盖了系统实验要求的消融和交互分析步骤；系统实验建议的双因素方差分析未做，但配对差异分析承担了相同验证作用。

作者依据（p007_00233）：We therefore cross three matrix conditions (no correction, the three directed pairs, the full T including cat↔dog) with the presence of CutMix, at otherwise identical recipes (Tables 2 and 3).

作者依据（p007_00234）：On its own, CutMix lifts plain cross-entropy by +7.2 points (p = 4×10−20), from 0.852 to 0.923, which is a large effect — the same failure, memorising corrupted labels, is being suppressed two different ways. But the matrix is still worth +4.4 points on top of CutMix (0.923 →0.968, 99 vs. 16 discordant images, p = 9 × 10−16), and +4.3 in a seed-matched two-seed ensemble comparison (0.929 vs. 0.972, p = 6 × 10−18). CutMix in turn is worth only +1.2 on top of correction (p = 0.010).

作者依据（p007_00235）：Comparing the two corrected rows, adding cat↔dog to the matrix is worth +0.3 points with CutMix (p = 0.41) and −0.5 without it (p = 0.32): in neither condition is it measurably better, and the point estimates do not share a sign.

系统依据（G002）：在相同噪声数据上训练四个变体：CE、CE+CutMix、前向校正、前向校正+CutMix。

系统依据（G002）：每个变体5个种子，评估干净子集准确率。

系统依据（G002）：计算前向校正和CutMix的主效应及交互效应（双因素方差分析）。

## G003 不同骨干网络下的方法有效性验证

检验前向校正方法在多种骨干网络（如ResNet-18、WideResNet-28-10、VGG-16）上是否均能带来干净准确率提升，验证方法的泛化性。

覆盖结论：证据不足

对应作者实验：待补充

### 主张一致性

未满足：系统实验验证前向校正方法在不同骨干网络上的泛化性；作者实验未报告更换骨干网络（如ResNet-18、WideResNet、VGG）的结果，缺少该主张的证据。

系统依据（G003）：检验前向校正方法在多种骨干网络（如ResNet-18、WideResNet-28-10、VGG-16）上是否均能带来干净准确率提升，验证方法的泛化性。

系统依据（G003）：前向校正在所有骨干上均优于标准交叉熵，且提升幅度与骨干无关或呈正相关。

### 研究目标一致性

未满足：作者实验未针对骨干网络泛化性这一验证目标展开。

系统依据（G003）：检验前向校正方法在多种骨干网络（如ResNet-18、WideResNet-28-10、VGG-16）上是否均能带来干净准确率提升，验证方法的泛化性。

### 实验因素一致性

未满足：关键因素“实验对象”缺失：作者实验仅使用PreActResNet-18，未涉及其他骨干网络。

系统依据（G003）：ResNet-18

系统依据（G003）：WideResNet-28-10

系统依据（G003）：VGG-16

### 实验流程一致性

未满足：缺少在不同骨干上训练和比较的关键步骤。

系统依据（G003）：对每个骨干网络，分别训练标准交叉熵、ELR和前向校正模型。

系统依据（G003）：在干净子集上评估准确率，比较前向校正相对于基线的提升。

## G004 低数据与长尾分布下的鲁棒性评估

检验方法在训练数据减少或类别不均衡时的表现，验证其数据效率和长尾鲁棒性。

覆盖结论：证据不足

对应作者实验：待补充

### 主张一致性

未满足：系统实验验证方法在低数据和长尾分布下的鲁棒性；作者实验未报告减少训练数据或构造长尾分布的结果，缺少该主张的证据。

系统依据（G004）：检验方法在训练数据减少或类别不均衡时的表现，验证其数据效率和长尾鲁棒性。

系统依据（G004）：前向校正在低数据下仍优于基线，且提升幅度可能更大。

系统依据（G004）：在长尾设置下，前向校正能改善尾部类别的准确率。

### 研究目标一致性

未满足：作者实验未针对数据效率和长尾鲁棒性这一验证目标展开。

系统依据（G004）：检验方法在训练数据减少或类别不均衡时的表现，验证其数据效率和长尾鲁棒性。

### 实验因素一致性

未满足：关键因素“数据集”缺失：作者实验未使用10%、25%、50%训练数据或长尾分布设置。

系统依据（G004）：CIFAR-10（合成类别相关噪声，分别使用10%、25%、50%训练数据；以及构造长尾分布，不平衡因子10）

### 实验流程一致性

未满足：缺少在低数据或长尾设置下训练和评估的关键步骤。

系统依据（G004）：在10%、25%、50%训练数据上分别训练前向校正、交叉熵和ELR，评估干净子集准确率。

系统依据（G004）：构造长尾分布（不平衡因子10），重复训练和评估。

## G005 噪声转移矩阵的结构恢复准确性验证

验证仅利用标签边缘分布和试点模型混淆矩阵恢复三个有向翻转及其翻转率的能力，以及发现对称猫狗翻转对的能力，对应主张1和2。

覆盖结论：充分覆盖

对应作者实验：R001 结构恢复与干净探针验证

### 主张一致性

满足：系统实验验证仅利用边缘分布和试点模型混淆矩阵恢复有向翻转和对称对的能力；作者实验R001报告了从边缘分布恢复三个有向翻转及翻转率，并通过试点模型混淆矩阵发现对称猫狗对，覆盖了核心主张。

作者依据（p001_00014）：From label marginals alone, under the sparse transition structure we state explicitly in Section 2, we recover three directed flips (bird→airplane, truck→automobile, deer→horse); a pilot network’s confusion matrix exposes a fourth, bidirectional pair (cat↔dog) that the marginals cannot reveal.

作者依据（p002_00035）：receive no corrupted labels under the recovered model; the 1,868 such validation images
therefore form a clean probe whose only assumption is T itself, and we use it throughout.
We state the conditional explicitly and bound how wrong it could be (Section 2).

作者依据（p003_00121）：pilot model trained with plain cross-entropy on the noisy labels (100 epochs) assigns 47% of givencat validation images to dog and 42% of given-dog images to cat — essentially chance within the
pair — while its estimated accuracy on frog and ship, the two classes that are neither corrupted nor
intrinsically confusable, is 0.97–0.99. Chance-level behaviour inside one pair, in a network that
separates everything else, is the signature of a symmetric flip. Two further facts are consistent with
this reading: EM refinement puts the bidirectional flip rate at 0.40 like the others, and the corrected


系统依据（G005）：验证仅利用标签边缘分布和试点模型混淆矩阵恢复三个有向翻转及其翻转率的能力，以及发现对称猫狗翻转对的能力，对应主张1和2。

系统依据（G005）：有向翻转方向恢复准确率100%，翻转率估计误差小于0.01。

系统依据（G005）：对称猫狗翻转对在边缘分布中不可见，但通过混淆矩阵能以高召回率检测。

### 研究目标一致性

满足：两者均旨在验证结构恢复的可行性，包括有向翻转和对称对的检测，验证目标一致。

作者依据（p002_00044）：What makes the recovery well posed is a sparsity assumption, which we therefore state rather than leave implicit. We assume (i) each class has at most one outgoing flip and all flip rates are equal, so the excess/deficit pattern determines both the direction and the rate, and (ii) the class prior is uniform, which holds by construction here (4,500 training images per class).

系统依据（G005）：验证仅利用标签边缘分布和试点模型混淆矩阵恢复三个有向翻转及其翻转率的能力，以及发现对称猫狗翻转对的能力，对应主张1和2。

### 实验因素一致性

满足：数据集（CIFAR-10合成噪声）、任务设置（使用边缘分布和试点模型混淆矩阵）、指标（恢复方向、翻转率误差、对称对检测）和对照（真实矩阵、仅边缘分布）均对应；系统实验要求10次重复，作者实验为单次恢复，重复次数差异按合理对应处理。

作者依据（p002_00042）：Train and validation arrays are uint8 CIFAR-10 images; the validation labels are corrupted by the same process as the training labels, so noisy-label agreement is not a valid model-selection criterion. The backbone is exactly the provided PreActResNet-18; no pretrained weights and no external data are used. Every training run uses at most 100 epochs over 45,000 images.

作者依据（p002_00044）：We assume (i) each class has at most one outgoing flip and all flip rates are equal, so the excess/deficit pattern determines both the direction and the rate, and (ii) the class prior is uniform, which holds by construction here (4,500 training images per class). Under (i)–(ii) the observed excess and deficit give r = 0.40.

作者依据（p003_00122）：Estimated matrix.
EM refinement of the flip rates using out-of-fold posteriors converges to 0.38–
0.41 for every pair, consistent with a single rate r = 0.40:

系统依据（G005）：CIFAR-10（合成类别相关噪声，已知真实转移矩阵）

系统依据（G005）：使用标签边缘分布和试点模型（标准交叉熵训练100轮）的混淆矩阵进行结构恢复，假设每类至多一个出向翻转且翻转率相等，真实类别先验均匀。

系统依据（G005）：恢复的翻转方向准确率

系统依据（G005）：翻转率估计的绝对误差

系统依据（G005）：对称翻转对检测的召回率

系统依据（G005）：真实转移矩阵（作为参照）

系统依据（G005）：仅使用边缘分布的恢复（不借助混淆矩阵）

### 实验流程一致性

满足：作者实验执行了利用边缘分布恢复有向翻转、训练试点模型检测对称对、EM细化翻转率等关键步骤，覆盖了系统实验要求的流程；系统实验的多次重复和误差统计未做，但核心恢复步骤等效。

作者依据（p002_00043）：Marginal signatures.
Let T[i, j] = P(given = j | true = i) and let nj be the observed fraction
of given label j. If the true class prior is uniform, then n = T ⊤c with ci = 1/10. The observed
marginals (Fig. 1, right) show three classes over-represented at ≈0.14 (airplane, automobile, horse)
and three depleted at ≈0.06 (bird, deer, truck), while cat and dog sit at the uniform value. This is
the signature of three directed flips at rate r: r/(1 −r) ≈0.4/0.6 explains the observed 0.14 vs
0.06 exactly.

作者依据（p003_00121）：pilot model trained with plain cross-entropy on the noisy labels (100 epochs) assigns 47% of givencat validation images to dog and 42% of given-dog images to cat — essentially chance within the
pair — while its estimated accuracy on frog and ship, the two classes that are neither corrupted nor
intrinsically confusable, is 0.97–0.99. Chance-level behaviour inside one pair, in a network that
separates everything else, is the signature of a symmetric flip. Two further facts are consistent with
this reading: EM refinement puts the bidirectional flip rate at 0.40 like the others, and the corrected


作者依据（p003_00122）：Estimated matrix.
EM refinement of the flip rates using out-of-fold posteriors converges to 0.38–
0.41 for every pair, consistent with a single rate r = 0.40:

作者依据（p003_00124）：An important consequence of the graph of flips is that classes {2, 4, 6, 8, 9} receive no corrupted labels from any other class: every sample given one of those labels is genuinely that class. The subset is selected by the given label alone, from the provided validation labels; it does not depend on any model of ours, so a reader can reconstruct the same 1,868 images from the released data without re-running our pipeline.

系统依据（G005）：生成10组独立的噪声标签（相同真实转移矩阵，不同随机种子）。

系统依据（G005）：对每组，仅利用标签边缘分布恢复有向翻转方向和翻转率。

系统依据（G005）：训练试点模型（标准交叉熵），利用其混淆矩阵检测对称翻转对。

系统依据（G005）：将恢复的转移矩阵与真实矩阵比较，计算方向准确率和翻转率误差。

## G006 无偏干净准确率估计器的蒙特卡洛验证

通过蒙特卡洛模拟验证无偏估计器的偏差和标准差，并检验其用于模型选择的有效性，对应主张8。

覆盖结论：充分覆盖

对应作者实验：R002 无偏干净准确率估计器的蒙特卡洛验证

### 主张一致性

满足：系统实验验证无偏估计器的偏差、标准差及模型选择有效性；作者实验R002报告了蒙特卡洛偏差-0.001、标准差0.015，并检验了估计器排序一致性，覆盖了核心主张。

作者依据（p001_00014）：We give an unbiased clean-accuracy estimator for noisy validation, validated by 100 MonteCarlo replicates (bias −0.001, standard deviation 0.015), and use it rather than noisy-label agreement for model selection.

作者依据（p002_00037）：noisy confusion and characterise it properly: across 100 Monte-Carlo replicates with fresh
priors and fresh confusion matrices it is unbiased (bias −0.001) with a standard deviation of
0.015, which sets the resolution of every estimate we report. We use it for model selection
instead of noisy-label agreement.

作者依据（p004_00162）：We validated the estimator in a Monte-Carlo study rather than a single run. In 100 replicates, each drawing a fresh clean class prior and a fresh clean confusion matrix, sampling 5,000 points through the recovered T and estimating from predictions only, the bias is −0.001 and the standard deviation of the estimate around the truth is 0.015; 82% of estimates land within 2 points.

系统依据（G006）：通过蒙特卡洛模拟验证无偏估计器的偏差和标准差，并检验其用于模型选择的有效性，对应主张8。

系统依据（G006）：估计器偏差接近0（如-0.001），标准差约0.015。

系统依据（G006）：估计器能正确排序不同模型的干净准确率（斯皮尔曼相关系数>0.9）。

### 研究目标一致性

满足：两者均旨在验证估计器的无偏性和方差，并评估其用于模型选择的能力，验证目标一致。

作者依据（p004_00162）：We validated the estimator in a Monte-Carlo study rather than a single run. In 100 replicates, each drawing a fresh clean class prior and a fresh clean confusion matrix, sampling 5,000 points through the recovered T and estimating from predictions only, the bias is −0.001 and the standard deviation of the estimate around the truth is 0.015; 82% of estimates land within 2 points.

系统依据（G006）：通过蒙特卡洛模拟验证无偏估计器的偏差和标准差，并检验其用于模型选择的有效性，对应主张8。

### 实验因素一致性

满足：数据集（模拟数据，已知真实转移矩阵和干净混淆矩阵）、任务设置（蒙特卡洛模拟）、指标（偏差、标准差、排序一致性）和对照（干净子集探针、真实准确率）均对应；系统实验要求1000次重复，作者实验为100次，重复次数差异按合理对应处理。

作者依据（p004_00162）：We validated the estimator in a Monte-Carlo study rather than a single run. In 100 replicates, each
drawing a fresh clean class prior and a fresh clean confusion matrix, sampling 5,000 points through
the recovered T and estimating from predictions only, the bias is −0.001 and the standard deviation
of the estimate around the truth is 0.015; 82% of estimates land within 2 points. The bootstrap on
the real validation set gives the same spread (0.016 for the single-seed model, 0.017 for the threeseed ensemble), which is the honest resolution of every estimate in Table 1. A degenerate predictor
th

作者依据（p004_00162）：A degenerate predictor that copies its own (noisy) training label is estimated at 1.46, confirming that the inversion is only meaningful for a genuine classifier — which is why we never interpret single-class values and never let the estimator overturn the clean-subset measurement.

系统依据（G006）：模拟数据：设定干净混淆矩阵C和先验，生成预测-标签联合分布Q=CΠ，其中Π由真实转移矩阵和先验决定

系统依据（G006）：在已知真实转移矩阵和干净混淆矩阵的条件下，模拟大量样本，计算估计器的偏差和标准差。

系统依据（G006）：估计偏差

系统依据（G006）：估计标准差

系统依据（G006）：与真实干净准确率的相关系数

系统依据（G006）：干净子集探针准确率（作为参照）

系统依据（G006）：真实干净准确率（作为金标准）

### 实验流程一致性

满足：作者实验执行了蒙特卡洛重复采样、计算偏差和标准差、与真实准确率比较、以及检验排序一致性等关键步骤，覆盖了系统实验要求的流程；系统实验的1000次重复和样本量5000，作者实验为100次重复和5000样本，核心步骤等效。

作者依据（p004_00162）：We validated the estimator in a Monte-Carlo study rather than a single run. In 100 replicates, each drawing a fresh clean class prior and a fresh clean confusion matrix, sampling 5,000 points through the recovered T and estimating from predictions only, the bias is −0.001 and the standard deviation of the estimate around the truth is 0.015; 82% of estimates land within 2 points.

作者依据（p004_00162）：The bootstrap on
the real validation set gives the same spread (0.016 for the single-seed model, 0.017 for the threeseed ensemble), which is the honest resolution of every estimate in Table 1. A degenerate predictor
that copies its own (noisy) training label is estimated at 1.46, confirming that the inversion is only
meaningful for a genuine classifier — which is why we never interpret single-class values and never
let the estimator overturn the clean-subset measurement.

作者依据（p004_00162）：A degenerate predictor that copies its own (noisy) training label is estimated at 1.46, confirming that the inversion is only meaningful for a genuine classifier — which is why we never interpret single-class values and never let the estimator overturn the clean-subset measurement.

系统依据（G006）：设定真实转移矩阵T和干净混淆矩阵C（例如从训练好的模型获得），生成预测-标签联合分布。

系统依据（G006）：从联合分布中采样1000次，每次计算估计器的输出。

系统依据（G006）：计算估计值的偏差、标准差，并与真实干净准确率比较。

系统依据（G006）：在多个模型（不同训练轮数）上比较估计器排序与真实准确率排序的一致性。

## G007 转移矩阵估计误差对前向校正性能的敏感性分析

检验当恢复的转移矩阵存在误差时，前向校正方法的鲁棒性，界定方法的适用边界。

覆盖结论：证据不足

对应作者实验：待补充

### 主张一致性

未满足：系统实验检验转移矩阵估计误差对前向校正性能的敏感性，界定适用边界；作者实验未报告对转移矩阵添加扰动后的性能变化，缺少该主张的证据。

系统依据（G007）：检验当恢复的转移矩阵存在误差时，前向校正方法的鲁棒性，界定方法的适用边界。

系统依据（G007）：翻转率误差在±0.05内时，准确率下降不超过1%。

系统依据（G007）：翻转方向错误会导致显著性能下降，表明方向恢复的准确性至关重要。

### 研究目标一致性

未满足：作者实验未针对转移矩阵误差敏感性这一验证目标展开。

系统依据（G007）：检验当恢复的转移矩阵存在误差时，前向校正方法的鲁棒性，界定方法的适用边界。

### 实验因素一致性

未满足：关键因素“实验设置”缺失：作者实验未使用扰动后的转移矩阵进行训练和评估。

系统依据（G007）：在真实转移矩阵上添加不同水平的扰动（翻转率误差±0.01, ±0.05, ±0.1；翻转方向错误），训练前向校正模型。

### 实验流程一致性

未满足：缺少生成扰动矩阵、训练模型并评估准确率随扰动变化的关键步骤。

系统依据（G007）：生成真实转移矩阵的多个扰动版本。

系统依据（G007）：使用每个扰动矩阵训练前向校正模型，评估干净子集准确率。

系统依据（G007）：绘制准确率随扰动大小的变化曲线。

## G008 SCoRE细化阶段与负结果的定性分析

通过具体案例展示SCoRE阶段的行为，并分析猫/狗专家模型、测试时平衡先验校正等扩展尝试未带来改进的原因，对应主张6、7、10。

覆盖结论：充分覆盖

对应作者实验：R004 折外后验精炼（SCoRE）的验证；R007 对称对（cat↔dog）的专项分析与负结果；R008 其他消融：硬目标、置信度加权、TTA与集成

### 主张一致性

满足：系统实验通过案例展示SCoRE行为并分析猫/狗专家模型、测试时先验校正等负结果；作者实验R004报告SCoRE无统计显著改进，R007报告猫/狗专家模型和先验校正无改进，R008报告硬目标、置信度加权等消融，覆盖了核心主张。

作者依据（p001_00014）：An out-of-fold refinement stage, which we built and tuned, produces no resolved improvement (p = 0.11 for a single seed, p = 0.13 for a matched ensemble comparison) and we report it as a null result.

作者依据（p004_00155）：The out-of-fold variant reaches 0.9738, i.e. +0.27 over its own forward-corrected base model (p = 0.46) and +0.21 over the in-sample variant (p = 0.59). The ordering is the one the memorisation argument predicts, so the mechanism is plausible, but at the resolution of our 1,868-image clean subset no refinement increment is statistically resolved.

作者依据（p001_00014）：Correcting the symmetric pair explicitly adds nothing measurable, and the pair is dominated by seed variance rather than by any modelling choice we tested.

作者依据（p005_00181）：Seed 0 of the no-CutMix recipe scored 0.52 on cat/dog while the CutMix seed scored 0.83, which looked like evidence that CutMix — rather than the pair correction — is what recovers the symmetric pair. A second no-CutMix seed scores 0.82, and the independent agreement statistic says the same (implied 0.46 vs. 0.76 without CutMix, 0.75 and 0.71 with it). The CutMix effect on this pair is therefore not resolved at two seeds per condition, and we do not claim it.

作者依据（p007_00237）：A dedicated binary cat/dog specialist, trained from scratch on the 9,000 cat/dog images with a 2 × 2 forward correction, is worse than the 10-class model: it reaches clean species accuracy of 0.55–0.60, at or below the bottom of the generalist’s 0.52–0.83 pair range.

作者依据（p008_00249）：mated clean accuracy from 0.936 to 0.932; the model’s marginal skew is informative and should not
be removed.

作者依据（p007_00236）：Hard refined targets lose about one point relative to soft targets, and confidence weighting does not help. Ensembling refined runs does not move the clean-subset measurement outside its sampling noise (±0.4% at n = 1,868). Test-time horizontal-flip averaging is neutral within noise (0.972 without TTA vs. 0.974 with); multi-crop TTA is also neutral (0.9781 vs. 0.9786 on the three-seed ensemble) and ten times slower, so we do not use it.

系统依据（G008）：通过具体案例展示SCoRE阶段的行为，并分析猫/狗专家模型、测试时平衡先验校正等扩展尝试未带来改进的原因，对应主张6、7、10。

系统依据（G008）：SCoRE与无SCoRE的准确率差异不显著（p>0.05），种子方差主导。

系统依据（G008）：猫/狗专家模型在猫/狗类别上未超过主模型，测试时先验校正无显著提升。

系统依据（G008）：定性案例显示SCoRE软目标与硬标签高度相似，导致改进有限。

### 研究目标一致性

满足：两者均旨在分析SCoRE及扩展尝试未带来改进的原因，验证目标一致。

作者依据（p004_00155）：We report this stage as a tested hypothesis, not as an established gain. Replacing out-of-fold targets with targets taken from a single model’s own training posteriors (the in-sample variant) changes nothing measurable: 0.9716 vs. 0.9711, p = 1.00 on the clean subset.

作者依据（p005_00180）：The cat/dog estimate is the exception: across corrected models it ranges from 0.52 to 0.83, and the spread is driven by the seed rather than by the method.

作者依据（p007_00237）：A control experiment on bird-vs-frog with synthetic 40% symmetric noise on the training labels reaches 0.74 clean validation accuracy within six epochs (the validation labels for that pair are uncorrupted, so this is a direct clean measurement), so the failure is specific to the cat/dog labels rather than to the training pipeline.

系统依据（G008）：通过具体案例展示SCoRE阶段的行为，并分析猫/狗专家模型、测试时平衡先验校正等扩展尝试未带来改进的原因，对应主张6、7、10。

### 实验因素一致性

满足：数据集（CIFAR-10合成噪声）、任务设置（训练包含SCoRE的模型、猫/狗专家模型、测试时先验校正）、指标（干净子集准确率、猫/狗准确率）和对照（无SCoRE、无专家模型、无先验校正）均对应；系统实验要求3种子，作者实验部分条件种子数较少，按合理对应处理。

作者依据（p004_00152）：Forward correction removes the systematic part of the noise, but the corrected model can still be
pulled toward whichever corrupted label it most recently memorised. A natural second stage replaces
the labels with model-derived soft targets. Training on the noisy labels and then re-using that same
model’s predictions on its own training data is biased — the model has memorised part of the noise
— so we build the targets out of fold. For each of k = 5 folds, a model is trained on four folds with
the forward-corrected loss; its temperature-scaled softmax is converted into a posterior over the tr

作者依据（p004_00154）：These posteriors become soft targets for a second training run over all 45,000 images with the same recipe, and we average several such runs and their horizontal flips.

作者依据（p005_00181）：Seed 0 of the no-CutMix recipe scored 0.52 on cat/dog while the CutMix seed scored 0.83, which looked like evidence that CutMix — rather than the pair correction — is what recovers the symmetric pair. A second no-CutMix seed scores 0.82, and the independent agreement statistic says the same (implied 0.46 vs. 0.76 without CutMix, 0.75 and 0.71 with it).

作者依据（p007_00237）：A dedicated binary cat/dog specialist, trained from scratch on the 9,000 cat/dog images with a 2 × 2 forward correction, is worse than the 10-class model: it reaches clean species accuracy of 0.55–0.60, at or below the bottom of the generalist’s 0.52–0.83 pair range.

作者依据（p007_00237）：A control experiment on bird-vs-frog with synthetic 40% symmetric noise on the training labels reaches 0.74 clean validation accuracy within six epochs (the validation labels for that pair are uncorrupted, so this is a direct clean measurement), so the failure is specific to the cat/dog labels rather than to the training pipeline.

作者依据（p008_00249）：mated clean accuracy from 0.936 to 0.932; the model’s marginal skew is informative and should not
be removed.

系统依据（G008）：CIFAR-10（合成类别相关噪声）

系统依据（G008）：训练包含SCoRE的完整模型，并实现猫/狗二分类专家模型和测试时平衡先验校正。

系统依据（G008）：干净子集准确率

系统依据（G008）：猫/狗类别准确率

系统依据（G008）：无SCoRE的前向校正

系统依据（G008）：无专家模型的基线

系统依据（G008）：无先验校正的基线

### 实验流程一致性

满足：作者实验执行了训练带/不带SCoRE模型并比较、训练猫/狗专家模型并比较、应用测试时先验校正并比较、以及定性分析等关键步骤，覆盖了系统实验要求的流程；系统实验要求的配对t检验，作者使用McNemar检验，核心对比步骤等效。

作者依据（p004_00152）：Forward correction removes the systematic part of the noise, but the corrected model can still be
pulled toward whichever corrupted label it most recently memorised. A natural second stage replaces
the labels with model-derived soft targets. Training on the noisy labels and then re-using that same
model’s predictions on its own training data is biased — the model has memorised part of the noise
— so we build the targets out of fold. For each of k = 5 folds, a model is trained on four folds with
the forward-corrected loss; its temperature-scaled softmax is converted into a posterior over the tr

作者依据（p004_00154）：These posteriors become soft targets for a second training run over all 45,000 images with the same recipe, and we average several such runs and their horizontal flips.

作者依据（p004_00155）：Replacing out-of-fold targets with targets taken from a single model’s own training posteriors (the in-sample variant) changes nothing measurable: 0.9716 vs. 0.9711, p = 1.00 on the clean subset. The out-of-fold variant reaches 0.9738, i.e. +0.27 over its own forward-corrected base model (p = 0.46) and +0.21 over the in-sample variant (p = 0.59).

作者依据（p005_00181）：Seed 0 of the no-CutMix recipe scored 0.52 on cat/dog while the CutMix seed scored 0.83, which looked like evidence that CutMix — rather than the pair correction — is what recovers the symmetric pair. A second no-CutMix seed scores 0.82, and the independent agreement statistic says the same (implied 0.46 vs. 0.76 without CutMix, 0.75 and 0.71 with it). The CutMix effect on this pair is therefore not resolved at two seeds per condition, and we do not claim it.

作者依据（p006_00212）：Using only the observed agreement on given-cat/given-dog validation images and r = 0.4 gives 0.60 (CE), 0.46 and 0.76 (no-CutMix seeds 0 and 1), 0.75 and 0.71 (CutMix seeds 0 and 2) and 0.71 (SCoRE, three seeds), which reproduces the full estimates’ ordering, including the seed reversal.

作者依据（p007_00237）：A dedicated binary cat/dog specialist, trained from scratch on the 9,000 cat/dog images with a 2 × 2 forward correction, is worse than the 10-class model: it reaches clean species accuracy of 0.55–0.60, at or below the bottom of the generalist’s 0.52–0.83 pair range. A control experiment on bird-vs-frog with synthetic 40% symmetric noise on the training labels reaches 0.74 clean validation accuracy within six epochs (the validation labels for that pair are uncorrupted, so this is a direct clean measurement), so the failure is specific to the cat/dog labels rather than to the training pipeline.

作者依据（p008_00249）：mated clean accuracy from 0.936 to 0.932; the model’s marginal skew is informative and should not
be removed.

作者依据（p007_00236）：Hard refined targets lose about one point relative to soft targets, and confidence weighting does not help. Ensembling refined runs does not move the clean-subset measurement outside its sampling noise (±0.4% at n = 1,868). Test-time horizontal-flip averaging is neutral within noise (0.972 without TTA vs. 0.974 with); multi-crop TTA is also neutral (0.9781 vs. 0.9786 on the three-seed ensemble) and ten times slower, so we do not use it.

系统依据（G008）：训练带SCoRE和不带SCoRE的模型，比较干净子集准确率，并进行配对t检验。

系统依据（G008）：训练猫/狗专家模型，在猫/狗样本上评估，并与主模型比较。

系统依据（G008）：应用测试时平衡先验校正，比较校正前后的准确率。

系统依据（G008）：选取典型样本，展示SCoRE软目标与硬标签的差异，分析未改进的原因。

## G009 训练与推理开销对比

量化前向校正方法相对于标准交叉熵和ELR的训练时间、内存和推理成本，验证其效率。

覆盖结论：证据不足

对应作者实验：待补充

### 主张一致性

未满足：系统实验量化前向校正方法的训练时间、内存和推理成本，验证其效率；作者实验未报告任何计算开销的测量结果，缺少该主张的证据。

系统依据（G009）：量化前向校正方法相对于标准交叉熵和ELR的训练时间、内存和推理成本，验证其效率。

系统依据（G009）：前向校正的训练时间与标准交叉熵相当（额外开销<5%），内存增加可忽略。

系统依据（G009）：推理延迟与基线相同，因为模型结构未变。

### 研究目标一致性

未满足：作者实验未针对效率验证目标展开。

系统依据（G009）：量化前向校正方法相对于标准交叉熵和ELR的训练时间、内存和推理成本，验证其效率。

### 实验因素一致性

未满足：关键因素“指标”缺失：作者实验未测量训练时间、内存或推理延迟。

系统依据（G009）：每轮训练时间（秒）

系统依据（G009）：峰值GPU内存（MB）

系统依据（G009）：推理延迟（毫秒/样本）

### 实验流程一致性

未满足：缺少在相同硬件上测量训练和推理开销的关键步骤。

系统依据（G009）：在相同硬件上分别运行标准交叉熵、ELR和前向校正训练，记录每轮时间和内存。

系统依据（G009）：在测试集上测量推理延迟。

系统依据（G009）：比较各方法的开销。

## G010 前向校正中转移矩阵组件的消融

通过移除或替换转移矩阵中的特定翻转（如有向翻转、对称猫狗翻转）来验证各结构组件对最终性能的贡献，对应主张3、5、6。

覆盖结论：充分覆盖

对应作者实验：R005 矩阵与增强的3×2消融实验；R007 对称对（cat↔dog）的专项分析与负结果

### 主张一致性

满足：系统实验通过移除或替换转移矩阵中的特定翻转来验证各结构组件的贡献；作者实验R005的3×2消融比较了无校正、仅有向校正、完整校正（含有向和对称对），R007进一步分析了对称对校正的效果，覆盖了核心主张。

作者依据（p007_00234）：The matrix survives strong augmentation. On its own, CutMix lifts plain cross-entropy by +7.2 points (p = 4×10−20), from 0.852 to 0.923, which is a large effect — the same failure, memorising corrupted labels, is being suppressed two different ways. But the matrix is still worth +4.4 points on top of CutMix (0.923 →0.968, 99 vs. 16 discordant images, p = 9 × 10−16), and +4.3 in a seed-matched two-seed ensemble comparison (0.929 vs. 0.972, p = 6 × 10−18).

作者依据（p007_00235）：Comparing the two corrected rows, adding cat↔dog to the matrix is worth +0.3 points with CutMix (p = 0.41) and −0.5 without it (p = 0.32): in neither condition is it measurably better, and the point estimates do not share a sign.

作者依据（p001_00014）：Correcting the symmetric pair explicitly adds nothing measurable, and the pair is dominated by seed variance rather than by any modelling choice we tested.

作者依据（p005_00181）：Seed 0 of the no-CutMix recipe scored 0.52 on cat/dog while the CutMix seed scored 0.83, which looked like evidence that CutMix — rather than the pair correction — is what recovers the symmetric pair. A second no-CutMix seed scores 0.82, and the independent agreement statistic says the same (implied 0.46 vs. 0.76 without CutMix, 0.75 and 0.71 with it). The CutMix effect on this pair is therefore not resolved at two seeds per condition, and we do not claim it.

系统依据（G010）：通过移除或替换转移矩阵中的特定翻转（如有向翻转、对称猫狗翻转）来验证各结构组件对最终性能的贡献，对应主张3、5、6。

系统依据（G010）：完整矩阵的准确率最高，仅有向翻转的准确率接近完整矩阵，仅对称翻转的准确率与单位矩阵无显著差异。

系统依据（G010）：显式校正对称猫狗翻转不带来可测量提升（p>0.05）。

### 研究目标一致性

满足：两者均旨在验证转移矩阵中各结构组件（有向翻转、对称对）对最终性能的贡献，验证目标一致。

作者依据（p007_00233）：in the absence of strong augmentation would be a curiosity, not a method. Second, should the
symmetric pair be corrected with the matrix we recovered, or left alone? We therefore cross three
matrix conditions (no correction, the three directed pairs, the full T including cat↔dog) with the
presence of CutMix, at otherwise identical recipes (Tables 2 and 3).

系统依据（G010）：通过移除或替换转移矩阵中的特定翻转（如有向翻转、对称猫狗翻转）来验证各结构组件对最终性能的贡献，对应主张3、5、6。

### 实验因素一致性

满足：数据集、任务设置、指标（干净子集准确率）和对照（完整矩阵、仅有向、仅对称、单位矩阵）均对应；系统实验要求5种子，作者实验使用种子0单次运行或两个种子，种子数差异按合理对应处理。

作者依据（p007_00228）：Table 2: The 3 × 2 ablation on the 1,868-image clean validation subset (seed 0; each cell a separate 100-epoch run). The effect rows are paired McNemar differences computed column-wise for the correction and row-wise for CutMix.

作者依据（p007_00232）：Table 3: The symmetric-pair half of the grid of Table 2: adding the cat↔dog exchange to the
transition matrix does not help in either augmentation condition.

系统依据（G010）：CIFAR-10（合成类别相关噪声）

系统依据（G010）：相同训练设置，改变前向校正使用的转移矩阵：完整矩阵、仅三个有向翻转、仅对称猫狗翻转、无翻转（单位矩阵）。

系统依据（G010）：干净验证子集准确率

系统依据（G010）：标准交叉熵（无校正）

系统依据（G010）：完整前向校正

### 实验流程一致性

满足：作者实验构造了不同转移矩阵变体（无校正、仅有向、完整），训练模型并在干净子集上评估，比较差异并进行统计检验，覆盖了系统实验要求的消融步骤；系统实验要求的“仅对称”变体未单独训练，但通过完整矩阵与仅有向矩阵的对比间接评估了对称对校正的效果，核心验证作用等效。

作者依据（p007_00233）：We therefore cross three matrix conditions (no correction, the three directed pairs, the full T including cat↔dog) with the presence of CutMix, at otherwise identical recipes (Tables 2 and 3).

作者依据（p007_00234）：On its own, CutMix lifts plain cross-entropy by +7.2 points (p = 4×10−20), from 0.852 to 0.923, which is a large effect — the same failure, memorising corrupted labels, is being suppressed two different ways. But the matrix is still worth +4.4 points on top of CutMix (0.923 →0.968, 99 vs. 16 discordant images, p = 9 × 10−16), and +4.3 in a seed-matched two-seed ensemble comparison (0.929 vs. 0.972, p = 6 × 10−18). CutMix in turn is worth only +1.2 on top of correction (p = 0.010).

作者依据（p007_00235）：Comparing the two corrected rows, adding cat↔dog to the matrix is worth +0.3 points with CutMix (p = 0.41) and −0.5 without it (p = 0.32): in neither condition is it measurably better, and the point estimates do not share a sign.

系统依据（G010）：构造四个转移矩阵变体：完整、仅有向、仅对称、单位。

系统依据（G010）：分别用每个矩阵进行前向校正训练，评估干净子集准确率。

系统依据（G010）：比较各变体与完整方法的差异，并进行统计检验。

## G011 SCoRE细化阶段的消融

验证SCoRE阶段是否带来统计上可分辨的改进，对应主张7。

覆盖结论：充分覆盖

对应作者实验：R004 折外后验精炼（SCoRE）的验证

### 主张一致性

满足：系统实验验证SCoRE阶段是否带来统计上可分辨的改进；作者实验R004报告SCoRE相对于前向校正基础模型无统计显著提升（p=0.11单种子，p=0.13匹配集成），覆盖了核心主张。

作者依据（p001_00014）：An out-of-fold refinement stage, which we built and tuned, produces no resolved improvement (p = 0.11 for a single seed, p = 0.13 for a matched ensemble comparison) and we report it as a null result.

作者依据（p004_00155）：The out-of-fold variant reaches 0.9738, i.e. +0.27 over its own forward-corrected base model (p = 0.46) and +0.21 over the in-sample variant (p = 0.59). The ordering is the one the memorisation argument predicts, so the mechanism is plausible, but at the resolution of our 1,868-image clean subset no refinement increment is statistically resolved.

系统依据（G011）：验证SCoRE阶段是否带来统计上可分辨的改进，对应主张7。

系统依据（G011）：SCoRE与无SCoRE的准确率差异不显著（p>0.05），效应量小。

系统依据（G011）：SCoRE的种子方差较大，表明其效果不稳定。

### 研究目标一致性

满足：两者均旨在检验SCoRE细化阶段的效果，验证目标一致。

作者依据（p004_00155）：We report this stage as a tested hypothesis, not as an established gain. Replacing out-of-fold targets with targets taken from a single model’s own training posteriors (the in-sample variant) changes nothing measurable: 0.9716 vs. 0.9711, p = 1.00 on the clean subset.

系统依据（G011）：验证SCoRE阶段是否带来统计上可分辨的改进，对应主张7。

### 实验因素一致性

满足：数据集、任务设置（相同训练设置，比较有无SCoRE）、指标（干净子集准确率）和对照（无SCoRE的前向校正）均对应；系统实验要求5种子，作者实验使用1种子或3种子集成，种子数差异按合理对应处理。

作者依据（p004_00152）：Forward correction removes the systematic part of the noise, but the corrected model can still be
pulled toward whichever corrupted label it most recently memorised. A natural second stage replaces
the labels with model-derived soft targets. Training on the noisy labels and then re-using that same
model’s predictions on its own training data is biased — the model has memorised part of the noise
— so we build the targets out of fold. For each of k = 5 folds, a model is trained on four folds with
the forward-corrected loss; its temperature-scaled softmax is converted into a posterior over the tr

作者依据（p004_00154）：These posteriors become soft targets for a second training run over all 45,000 images with the same recipe, and we average several such runs and their horizontal flips.

系统依据（G011）：CIFAR-10（合成类别相关噪声）

系统依据（G011）：相同训练设置，比较有无SCoRE的前向校正模型。

系统依据（G011）：干净验证子集准确率

系统依据（G011）：无SCoRE的前向校正

### 实验流程一致性

满足：作者实验训练了带SCoRE和不带SCoRE的模型，在干净子集上比较准确率并进行配对统计检验，覆盖了系统实验要求的消融步骤；系统实验要求的5种子配对t检验，作者使用McNemar检验且种子数较少，核心对比步骤等效。

作者依据（p004_00152）：Forward correction removes the systematic part of the noise, but the corrected model can still be
pulled toward whichever corrupted label it most recently memorised. A natural second stage replaces
the labels with model-derived soft targets. Training on the noisy labels and then re-using that same
model’s predictions on its own training data is biased — the model has memorised part of the noise
— so we build the targets out of fold. For each of k = 5 folds, a model is trained on four folds with
the forward-corrected loss; its temperature-scaled softmax is converted into a posterior over the tr

作者依据（p004_00154）：These posteriors become soft targets for a second training run over all 45,000 images with the same recipe, and we average several such runs and their horizontal flips.

作者依据（p004_00155）：Replacing out-of-fold targets with targets taken from a single model’s own training posteriors (the in-sample variant) changes nothing measurable: 0.9716 vs. 0.9711, p = 1.00 on the clean subset. The out-of-fold variant reaches 0.9738, i.e. +0.27 over its own forward-corrected base model (p = 0.46) and +0.21 over the in-sample variant (p = 0.59).

系统依据（G011）：训练无SCoRE的前向校正模型（5种子）。

系统依据（G011）：训练带SCoRE的前向校正模型（5种子）。

系统依据（G011）：比较干净子集准确率，进行配对t检验，并计算效应量。

## G012 训练配方组件的消融

验证RandAugment、CutMix、权重衰减等训练配方组件对前向校正方法性能的贡献，确保增益来自结构信息而非训练配方。

覆盖结论：部分覆盖

对应作者实验：R005 矩阵与增强的3×2消融实验；R008 其他消融：硬目标、置信度加权、TTA与集成

### 主张一致性

满足：系统实验验证训练配方组件（RandAugment、CutMix、权重衰减、EMA）对前向校正方法性能的贡献；作者实验R005通过有无CutMix的对比验证了CutMix的贡献，R008通过硬目标、置信度加权、TTA等消融间接涉及配方组件，但未系统移除RandAugment、权重衰减和EMA。核心主张“确保增益来自结构信息而非训练配方”在R005中通过矩阵校正与CutMix的交互分析得到部分验证，但配方组件的全面消融不完整。

作者依据（p007_00234）：The matrix survives strong augmentation. On its own, CutMix lifts plain cross-entropy by +7.2 points (p = 4×10−20), from 0.852 to 0.923, which is a large effect — the same failure, memorising corrupted labels, is being suppressed two different ways. But the matrix is still worth +4.4 points on top of CutMix (0.923 →0.968, 99 vs. 16 discordant images, p = 9 × 10−16), and +4.3 in a seed-matched two-seed ensemble comparison (0.929 vs. 0.972, p = 6 × 10−18).

作者依据（p007_00234）：On its own, CutMix lifts plain cross-entropy by +7.2 points (p = 4×10−20), from 0.852 to 0.923, which is a large effect — the same failure, memorising corrupted labels, is being suppressed two different ways. But the matrix is still worth +4.4 points on top of CutMix (0.923 →0.968, 99 vs. 16 discordant images, p = 9 × 10−16), and +4.3 in a seed-matched two-seed ensemble comparison (0.929 vs. 0.972, p = 6 × 10−18). CutMix in turn is worth only +1.2 on top of correction (p = 0.010).

作者依据（p007_00236）：Hard refined targets lose about one point relative to soft targets, and confidence weighting does not help. Ensembling refined runs does not move the clean-subset measurement outside its sampling noise (±0.4% at n = 1,868). Test-time horizontal-flip averaging is neutral within noise (0.972 without TTA vs. 0.974 with); multi-crop TTA is also neutral (0.9781 vs. 0.9786 on the three-seed ensemble) and ten times slower, so we do not use it.

系统依据（G012）：验证RandAugment、CutMix、权重衰减等训练配方组件对前向校正方法性能的贡献，确保增益来自结构信息而非训练配方。

系统依据（G012）：移除CutMix导致最大性能下降，移除RandAugment次之，权重衰减和EMA影响较小。

系统依据（G012）：前向校正的增益在控制配方后仍然存在。

### 研究目标一致性

满足：两者均旨在评估训练配方组件对性能的贡献，验证目标一致。

作者依据（p007_00233）：in the absence of strong augmentation would be a curiosity, not a method. Second, should the
symmetric pair be corrected with the matrix we recovered, or left alone? We therefore cross three
matrix conditions (no correction, the three directed pairs, the full T including cat↔dog) with the
presence of CutMix, at otherwise identical recipes (Tables 2 and 3).

系统依据（G012）：验证RandAugment、CutMix、权重衰减等训练配方组件对前向校正方法性能的贡献，确保增益来自结构信息而非训练配方。

### 实验因素一致性

未满足：关键因素“实验设置”不完整：系统实验要求逐个移除RandAugment、CutMix、权重衰减和EMA，作者实验仅涉及CutMix的有无（R005）以及硬目标、置信度加权、TTA等（R008），未系统移除RandAugment、权重衰减和EMA，缺少这些组件的消融。

作者依据（p007_00228）：Table 2: The 3 × 2 ablation on the 1,868-image clean validation subset (seed 0; each cell a separate 100-epoch run). The effect rows are paired McNemar differences computed column-wise for the correction and row-wise for CutMix.

作者依据（p007_00236）：Hard refined targets lose about one point relative to soft targets, and confidence weighting does not help. Ensembling refined runs does not move the clean-subset measurement outside its sampling noise (±0.4% at n = 1,868). Test-time horizontal-flip averaging is neutral within noise (0.972 without TTA vs. 0.974 with); multi-crop TTA is also neutral (0.9781 vs. 0.9786 on the three-seed ensemble) and ten times slower, so we do not use it.

系统依据（G012）：相同训练设置，逐个移除RandAugment、CutMix、权重衰减（设为0）或指数移动平均。

系统依据（G012）：在完整配方基础上，分别移除RandAugment、CutMix、权重衰减和EMA。

### 实验流程一致性

未满足：缺少逐个移除RandAugment、权重衰减和EMA并评估性能下降的关键步骤。

系统依据（G012）：在完整配方基础上，分别移除RandAugment、CutMix、权重衰减和EMA。

系统依据（G012）：训练每个变体，评估干净子集准确率。

系统依据（G012）：比较各组件移除后的性能下降。
