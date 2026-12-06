# Evaluation Plan

## Research Goal

{ "research_problem": "Under class-dependent, structured label noise, some structures such as symmetric flip pairs are invisible in the label marginal distribution. How can the noise transition structure be recovered from noisy data, and which structures require explicit correction versus regularization to improve clean image-classification accuracy under a fixed budget?", "objectives": [ "Recover a sparse class-dependent noise transition matrix without clean validation data or disclosed noise rates and structure.", "Provide reliable measures of clean accuracy for a noisy validation set, including a clean-subset probe and an unbiased estimator.", "Distinguish and validate the effects of directed flips and symmetric flips on model performance, and provide targeted recommendations.", "Compare structure-aware correction with structure-agnostic robust learning using a fixed backbone and a 100-epoch training budget." ], "core_claims": [ "Under sparse transition assumptions, label marginals alone recover three directed flips (bird to airplane, truck to automobile, and deer to horse) and their rates.", "The symmetric cat-dog flip pair is invisible in label marginals and requires a pilot model's confusion matrix for discovery.", "Forward loss correction using the recovered transition matrix substantially improves accuracy on the clean validation subset over ordinary cross-entropy training.", "Forward correction and CutMix partially overlap in counteracting label-noise memorization but are not interchangeable; combining them achieves the best performance.", "Providing the recovered transition matrix to the structure-agnostic ELR method improves clean accuracy, indicating that gains mainly come from structural information rather than the training recipe.", "Explicitly correcting the symmetric cat-dog flips yields no measurable performance improvement; estimates for this pair are dominated by seed variance.", "The out-of-fold posterior refinement stage (SCoRE) yields no statistically distinguishable improvement on the clean subset and should be reported as a null result.", "The proposed unbiased clean-accuracy estimator has bias -0.001 and standard deviation 0.015 in Monte Carlo simulations and can support model selection on noisy validation data.", "Under a fixed 100-epoch budget, structure-aware forward correction outperforms the structure-agnostic ELR baseline.", "Extensions including specialist cat/dog binary classifiers and balanced-prior correction at test time yield no improvement and constitute negative results." ], "proposed_method": "The paper proposes structure-aware label-noise handling. It combines label marginals, a pilot model's confusion matrix, and EM refinement to recover a sparse class-dependent transition matrix. It uses this matrix for forward loss correction together with standard augmentation (RandAugment and CutMix). It also provides an out-of-fold posterior soft-target refinement stage (SCoRE) and an unbiased clean-accuracy estimator based on matrix inversion for evaluation and model selection on noisy validation data.", "key_method_details": [ "Structure recovery: identify directed flip directions and rates from excess/deficit patterns in class frequencies, assuming at most one outgoing flip per class, equal flip rates, and uniform true class priors. Use a pilot model's confusion matrix to discover symmetric pairs invisible in the marginals. Refine flip rates using EM as a consistency check.", "Forward loss correction: minimize L_fwd = -1/N Σ log[(pθ(x_i)^T T)_{y_i}], where T is the recovered transition matrix and y_i is the given noisy label. If T is correct, the clean posterior minimizes this objective, which is consistent for clean classification risk.", "Training recipe: SGD with Nesterov momentum, cosine learning-rate scheduling with 5 warm-up epochs, RandAugment, CutMix, weight decay 5×10^{-4}, and an exponential moving average of weights for evaluation.", "Out-of-fold posterior refinement (SCoRE): divide training data into 5 folds. For each fold, train on the other 4 with forward correction and generate temperature-scaled soft posteriors P(true=i|x,given=y) ∝ p_i(x) T[i,y] for the held-out fold. Fit temperature by minimizing forward-corrected negative log-likelihood on noisy labels (t=0.650). Use these out-of-fold posteriors as soft targets for a second training round on all data, averaging multiple runs and their horizontal flips.", "Unbiased clean-accuracy estimator: assuming noise is conditionally independent of the image given the true class, the observed prediction-label joint distribution factorizes as Q = CΠ, where Π[i,j]=P(true=i,given=j) and C[k,i]=P(pred=k|true=i). Compute c=(T^T)^{-1}n and Π[i,j]=T[i,j]c_i/n_j, then C=QΠ^{-1}. Estimate clean accuracy as Σ_i c_i C[i,i].", "Clean-subset probe: under the recovered transition matrix, classes {2,4,6,8,9} receive no incoming flips from other classes, so validation images with these given labels are clean. This model-independent subset is selected solely by given labels and measures clean accuracy without the estimator's assumptions." ], "scope_and_assumptions": [ "Structure recovery assumes sparse transitions: at most one outgoing flip per class, equal flip rates, and uniform true class priors.", "The clean-subset probe requires no undetected incoming flips into classes {2,4,6,8,9}. If this fails, subset accuracy is a pessimistic lower bound on true accuracy.", "The unbiased clean-accuracy estimator assumes noise is conditionally independent of images given the true class. Its accuracy depends on the recovered T; high per-class variance requires paired aggregation.", "All experiments use a fixed PreActResNet-18 backbone, no pretrained weights or external data, at most 100 epochs per training round, and 45,000 training images.", "Comparisons against structure-agnostic methods such as ELR apply only to the fixed 100-epoch setting and do not establish ELR's asymptotic performance." ], "missing_information": [ "The paper does not specify the pilot model's training details, such as whether it uses the same backbone and budget.", "The generation of out-of-fold posteriors for EM refinement is not described in detail.", "The SCoRE temperature-fitting procedure reports t=0.650 without optimization details.", "The Monte Carlo validation does not specify the distributions used for clean confusion matrices and priors." ] }

## Domain Routing

- Domain: Computer Science / Artificial Intelligence / Deep Learning / Classification Models
- Confidence: 0.82

## Claims

- Under sparse transition assumptions, label marginals alone recover three directed flips (bird to airplane, truck to automobile, and deer to horse) and their rates.
- The symmetric cat-dog flip pair is invisible in label marginals and requires a pilot model's confusion matrix for discovery.
- Forward loss correction using the recovered transition matrix substantially improves accuracy on the clean validation subset over ordinary cross-entropy training.
- Forward correction and CutMix partially overlap in counteracting label-noise memorization but are not interchangeable; combining them achieves the best performance.
- Providing the recovered transition matrix to the structure-agnostic ELR method improves clean accuracy, indicating that gains mainly come from structural information rather than the training recipe.
- Explicitly correcting the symmetric cat-dog flips yields no measurable performance improvement; estimates for this pair are dominated by seed variance.
- The out-of-fold posterior refinement stage (SCoRE) yields no statistically distinguishable improvement on the clean subset and should be reported as a null result.
- The proposed unbiased clean-accuracy estimator has bias -0.001 and standard deviation 0.015 in Monte Carlo simulations and can support model selection on noisy validation data.
- Under a fixed 100-epoch budget, structure-aware forward correction outperforms the structure-agnostic ELR baseline.
- Extensions including specialist cat/dog binary classifiers and balanced-prior correction at test time yield no improvement and constitute negative results.

## Evaluation Questions

- Can a sparse class-dependent noise transition matrix be recovered from noisy data alone, without clean validation data or disclosed noise rates and structure?
- Can clean accuracy be reliably estimated on a noisy validation set via a clean-subset probe and an unbiased estimator?
- Do directed flips and symmetric flips affect model performance differently, and what targeted recommendations follow?
- Does structure-aware forward correction outperform structure-agnostic robust learning (ELR) under a fixed backbone and 100-epoch budget?

## Metrics

- Clean-subset accuracy on given labels {2,4,6,8,9}
- Unbiased clean-accuracy estimate
- Overall noisy-validation accuracy
- Mean and standard deviation across seeds
- Estimated cat-dog flip rate and its seed variance
- Recovery error of the estimated transition matrix versus the injected ground truth
- Wall-clock training time per epoch
- Peak GPU memory
- Number of training rounds (SCoRE adds a second round)
- Inference latency per image
- Recovered flip directions and rates versus injected ground truth
- Per-class clean-subset accuracy
- Example misclassified images
- Per-class error rate
- Error rate grouped by flip role (source, target, symmetric, unaffected)
- Confusion between specific class pairs
- Bias of the estimated clean accuracy
- Standard deviation of the estimate
- Coverage of confidence intervals
- Spearman rank correlation between probe and estimator across models
- Absolute difference in estimated clean accuracy
- Paired per-seed differences
- Detected symmetric pair and estimated rate
- Agreement with injected ground truth
- Sensitivity to pilot training budget
- Recovery error of flip rates
- Recovery error
- Per-class accuracy for cat and dog
- Recovery error versus ground truth
- Seed variance

## Baselines

- Ordinary cross-entropy training
- ELR (structure-agnostic robust learning baseline)
- Naive noisy-validation accuracy (estimator baseline)
- Label-marginal-only transition recovery
- Forward correction with ground-truth transition matrix (upper bound)
- Forward correction with identity transition matrix

## Main Experiments

- Structure-aware forward correction vs. structure-agnostic baselines under fixed budget - Compare the proposed structure-aware forward loss correction (with recovered transition matrix T, RandAugment, CutMix) against ordinary cross-entropy training and the structure-agnostic ELR baseline on CIFAR-10 with injected sparse class-dependent label noise, using a fixed PreActResNet-18 backbone, 45,000 training images, and a 100-epoch budget. Clean accuracy is measured on the clean-subset probe (given labels in {2,4,6,8,9}) and via the unbiased estimator. Use the following setup: Generate the noisy training and validation sets by applying the sparse class-dependent transition to CIFAR-10 labels with fixed seed., Recover the transition matrix T from label marginals plus the pilot model confusion matrix, then refine with EM., Train forward-corrected model, cross-entropy model, and ELR model under identical settings for 100 epochs each, over 5 seeds., Evaluate each model on the clean-subset probe and compute the unbiased clean-accuracy estimate on the noisy validation set., Report mean, standard deviation, and paired significance tests between methods. Expected evidence includes Forward correction achieves higher clean-subset accuracy than cross-entropy and ELR, supporting the claim that structure-aware correction outperforms structure-agnostic learning under the fixed budget., If ELR matches or exceeds forward correction, the claim of superiority under the fixed budget is challenged., Estimator-based rankings agree with clean-subset rankings, supporting the estimator's use for model selection.
- Component ablation of forward correction, CutMix, and SCoRE - Isolate the contributions of forward loss correction, CutMix augmentation, and the SCoRE out-of-fold posterior refinement stage by removing or replacing each component while holding the rest of the recipe fixed. Use the following setup: Define the five variants and train each for 100 epochs over 5 seeds., Evaluate clean-subset accuracy and the unbiased estimator for each variant., Compute paired differences and confidence intervals between the full method and each ablated variant., Analyze the interaction between forward correction and CutMix to test partial overlap versus interchangeability. Expected evidence includes Removing forward correction or CutMix reduces clean accuracy, supporting their individual contributions., The combination of forward correction and CutMix yields the best accuracy, supporting partial overlap but non-interchangeability., SCoRE shows no statistically distinguishable improvement, supporting the null-result claim.
- Directed versus symmetric flip effects and correction necessity - Test whether explicitly correcting the symmetric cat-dog flip pair changes performance and whether directed flips require explicit correction, by comparing transition matrices that include or exclude the symmetric pair and by measuring seed variance of the pair's estimated rate. Use the following setup: Recover T from label marginals only and check whether the cat-dog pair appears., Recover T using the pilot model confusion matrix and compare the detected symmetric pair., Train the four variants over 5 seeds and evaluate clean-subset accuracy., Compute the variance of the estimated cat-dog flip rate across seeds and compare the accuracy of variants with and without explicit symmetric correction. Expected evidence includes Label marginals alone fail to reveal the cat-dog pair while the pilot confusion matrix reveals it, supporting the invisibility claim., Explicit symmetric correction yields no measurable improvement and the estimated rate is dominated by seed variance, supporting the claim that symmetric flips need regularization rather than explicit correction., Directed-flip correction improves accuracy, supporting the distinction between directed and symmetric flips.
- Backbone generalization of structure-aware correction - Check whether the gains of structure-aware forward correction over cross-entropy and ELR hold when the backbone is changed, using the same noisy data and 100-epoch budget. Use the following setup: Train forward correction, cross-entropy, and ELR on each backbone for 100 epochs over 3-5 seeds., Evaluate clean-subset accuracy and the unbiased estimator., Compare method rankings across backbones and report any rank reversals. Expected evidence includes Forward correction improves over cross-entropy and ELR on multiple backbones, supporting generality of the structural claim., Rank reversals on some backbones would challenge the generality and delimit the claim.
- Data-efficiency and class-imbalance sensitivity of structure recovery - Test whether structure recovery and forward correction remain effective when training data are reduced or class priors are made non-uniform, probing the uniform-prior assumption of the recovery procedure. Use the following setup: Subsample training data at each fraction and construct the long-tailed variant., Recover T under each setting and compare with the injected ground-truth transition., Train the three methods and evaluate clean-subset accuracy., Analyze degradation of recovery and accuracy as data shrink or priors skew. Expected evidence includes Recovery error grows and accuracy gains shrink as data decrease or priors become non-uniform, delimiting the uniform-prior assumption., Stable recovery and gains across settings would strengthen the claim of practical robustness.
- Training and inference cost of structure-aware correction - Quantify the computational overhead of structure recovery, forward correction, and SCoRE relative to cross-entropy and ELR under the fixed 100-epoch budget. Use the following setup: Instrument training to record per-epoch time and peak memory for each method., Record the additional cost of the pilot model, EM refinement, and the SCoRE second round., Measure inference latency on the same hardware., Report accuracy-versus-cost trade-offs. Expected evidence includes Forward correction adds negligible overhead over cross-entropy, while SCoRE roughly doubles training cost, informing the cost-benefit recommendation., If overhead is large relative to gains, the practical recommendation is weakened.
- Qualitative inspection of recovered structure and failure cases - Present the recovered transition matrix, the clean-subset selection, and representative success and failure cases to explain how structure recovery and correction behave. Use the following setup: Visualize the recovered versus injected transition matrix., Show per-class accuracy on the clean subset and identify classes with the largest gains and losses., Select representative correctly and incorrectly classified images for each method and explain the differences. Expected evidence includes Recovered directed flips match the injected bird→airplane, truck→automobile, and deer→horse flips, supporting recovery validity., Failure cases reveal conditions where correction is harmful, delimiting applicability.
- Error decomposition by flip type and class - Decompose classification errors by whether the true class is a source of a directed flip, a target of a directed flip, or part of the symmetric pair, to explain where gains originate. Use the following setup: Assign each class a flip role based on the injected transition., Compute per-class and grouped error rates for each method., Compare reductions in error across roles and identify which flip types drive the gains. Expected evidence includes Gains concentrate on classes involved in directed flips, supporting the structural explanation., Gains spread uniformly across all classes would suggest the improvement is not structure-specific.

## Auxiliary Experiments

- Monte Carlo validation of the unbiased clean-accuracy estimator - Validate the unbiased clean-accuracy estimator in simulation by drawing clean confusion matrices and class priors, applying known transition matrices, and comparing estimated versus true clean accuracy. Use the following setup: Specify distributions for clean confusion matrices and class priors and draw many samples., Apply known transition matrices to obtain noisy prediction-label joints., Compute the estimator and compare with ground-truth clean accuracy., Report bias, standard deviation, and interval coverage, and repeat with perturbed T. Expected evidence includes Bias near -0.001 and standard deviation near 0.015 support the estimator's accuracy claim., Large bias or variance under perturbed T delimits the estimator's dependence on recovery quality.
- Agreement between clean-subset probe and unbiased estimator - Check whether the model-independent clean-subset probe and the unbiased estimator rank models consistently on the noisy validation set, since the estimator relies on assumptions the probe does not. Use the following setup: Collect clean-subset accuracy and estimator values for all trained models., Compute rank correlation and paired differences., Identify settings where the two measures disagree and analyze the cause. Expected evidence includes High rank correlation supports using the estimator for model selection., Systematic disagreement indicates the estimator's assumptions are violated in some settings.
- Pilot model confusion matrix as a discovery tool for symmetric flips - Demonstrate through concrete cases that the pilot model's confusion matrix reveals the symmetric cat-dog pair that label marginals cannot, and characterize the pilot model's requirements. Use the following setup: Train pilot models at several epoch budgets., Extract confusion matrices and check whether the cat-dog pair is detected., Compare detected rates with the injected ground truth and with label-marginal recovery. Expected evidence includes The pilot confusion matrix consistently detects the cat-dog pair while marginals do not, supporting the discovery claim., Failure at short budgets delimits the pilot model's requirements.
- EM refinement and temperature fitting ablations - Test whether EM refinement of flip rates and the SCoRE temperature fit (t=0.650) contribute to recovery quality or accuracy, isolating their effects. Use the following setup: Run recovery with and without EM refinement and compare flip-rate error., Train forward-corrected models with each recovery variant., Run SCoRE with fitted versus fixed temperature and compare clean-subset accuracy. Expected evidence includes EM refinement reduces flip-rate error or leaves accuracy unchanged, clarifying its role as a consistency check., Temperature fitting shows no distinguishable effect, consistent with the SCoRE null result.
- Sensitivity to noise rate, sparsity, and augmentation strength - Scan the injected noise rate, the number of flip directions, and CutMix/RandAugment strength to identify the operating range of structure recovery and correction. Use the following setup: Vary the injected noise rate and the number of flip directions., Vary CutMix and RandAugment strength., Train and evaluate each setting and plot accuracy and recovery error versus the parameter. Expected evidence includes Recovery and gains persist across a range of noise rates and sparsity levels, defining the recommended operating range., Degradation beyond a threshold delimits the sparse-transition assumption.
- Negative results for specialist classifiers and balanced-prior correction - Document that specialist cat/dog binary classifiers and balanced-prior correction at test time yield no improvement, reporting them as negative results with failure analysis. Use the following setup: Implement each extension on top of forward correction., Train and evaluate over 5 seeds., Compare with forward correction alone and analyze why the extensions fail. Expected evidence includes No statistically distinguishable improvement supports reporting these as negative results., Any improvement would challenge the negative-result claim and require re-examination.

## Ablation

- Ablation of forward correction loss versus standard cross-entropy - Remove the forward correction from the loss while keeping all other components (RandAugment, CutMix, EMA, schedule) fixed, to isolate the contribution of the recovered transition matrix. Use the following setup: Train both variants over 5 seeds., Evaluate clean-subset accuracy and the estimator., Compute paired differences and confidence intervals. Expected evidence includes Forward correction improves clean-subset accuracy over cross-entropy, supporting the core correction claim., No improvement would challenge the value of the recovered transition matrix.
- Ablation of the recovered transition matrix source - Replace the recovered transition matrix with the ground-truth injected matrix, with an identity matrix, and with a matrix recovered from marginals only, to test how recovery quality affects correction. Use the following setup: Train each variant over 5 seeds., Evaluate clean-subset accuracy., Compare the recovered-T gap with the ground-truth-T upper bound. Expected evidence includes Recovered T approaches the ground-truth-T accuracy, supporting recovery quality., A large gap indicates recovery error limits correction.
- Ablation of SCoRE and its training rounds - Remove the SCoRE second training round and its out-of-fold posterior soft targets while keeping forward correction fixed, to test whether SCoRE contributes beyond the first round. Use the following setup: Train the variants over 5 seeds., Evaluate clean-subset accuracy and the estimator., Compute paired differences and confidence intervals and report the null result if applicable. Expected evidence includes No statistically distinguishable improvement supports the SCoRE null-result claim., A significant improvement would contradict the null-result claim.
- Ablation of augmentation components (RandAugment and CutMix) - Remove RandAugment and CutMix individually and jointly from the forward-corrected recipe to quantify their contributions and interaction with correction. Use the following setup: Train the four variants over 5 seeds., Evaluate clean-subset accuracy., Analyze the interaction to test partial overlap versus interchangeability. Expected evidence includes CutMix and forward correction each contribute, and their combination is best, supporting partial overlap., Full substitutability would challenge the non-interchangeability claim.

## Evaluation Dimensions

- functional / task_success: The plan must show that structure-aware forward correction improves clean accuracy on the noisy classification task.
- functional / correctness: Recovered transition matrices and the unbiased estimator must be validated against injected ground truth and simulation.
- functional / case_study: Qualitative inspection of recovered structure and failure cases explains how recovery and correction behave.
- functional / characterization: Error decomposition by flip type and class characterizes where gains originate.
- non_functional / accuracy: Clean-subset accuracy and unbiased clean-accuracy estimates are the primary outcome measures.
- non_functional / performance: Training time, memory, and inference latency quantify the overhead of the proposed method.
- non_functional / cost: Cost-benefit trade-offs of forward correction and SCoRE inform practical recommendations.
- non_functional / robustness: Sensitivity to noise rate, data fraction, class imbalance, and recovery error delimits the operating range.
- non_functional / generalization: Backbone generalization tests whether gains hold beyond PreActResNet-18.
- non_functional / data_quality: Recovery error versus injected ground truth measures the quality of the estimated transition structure.
- ablation / module_contribution: Component ablations isolate the contributions of forward correction, CutMix, SCoRE, EM refinement, and augmentation.
- ablation / parameter_sensitivity: Scans over noise rate, sparsity, augmentation strength, temperature, and pilot budget identify sensitive parameters.

## Expected Outputs

- Fixed PreActResNet-18 backbone without pretrained weights or external data
- 45,000 CIFAR-10 training images with injected sparse class-dependent label noise
- 100-epoch training budget per round
- SGD with Nesterov momentum and cosine schedule with 5 warm-up epochs
- Weight decay 5e-4 and EMA weights for evaluation
- Identical augmentation, optimizer, schedule, data splits, and random seeds across compared methods
- At least 5 seeds with mean, standard deviation, and paired significance tests
- Clean-subset probe using given labels {2,4,6,8,9}
- Noisy validation set for unbiased clean-accuracy estimation
- Same hardware and batch size for cost measurements
- Monte Carlo simulation harness with known ground-truth transition matrices for estimator validation

## Missing Information

- Exact injected noise rates and per-flip probabilities for the sparse class-dependent transition matrix are not specified.
- The number of seeds is stated as at least 5 for some experiments but 3-5 for the backbone generalization experiment; the exact seed set is unspecified.
- The second convolutional backbone and the vision transformer backbone are not fixed by name or version.
- The pilot model training budget values and the minimum budget needed for symmetric-pair detection are unspecified.
- The fixed temperature value used in the SCoRE temperature ablation is not specified beyond the fitted value 0.650.
- The CutMix and RandAugment strength grids for the sensitivity scan are not specified.
- The long-tailed class distribution parameters for the class-imbalance experiment are unspecified.
- Hardware specifications (GPU model, count, memory) for cost measurements are not provided.
- The exact data split sizes for the clean-subset probe and noisy validation set are not specified.
- The EM refinement stopping criteria and initialization are not specified.
- The Monte Carlo simulation distributions for clean confusion matrices and class priors are not specified.
- The statistical test procedure and significance threshold for paired comparisons are not specified.
- The specialist cat/dog classifier architecture and balanced-prior correction formula are not specified.
