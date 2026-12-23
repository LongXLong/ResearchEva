# AutoResearch artifacts

[scores.csv](scores.csv) contains 25 case records from eight systems across three research areas. InternAgent-1.5 contributes two drone-security cases. Each row identifies a case by system, area, and task.

* The 22 rows marked `scored` contain archived scores on a 0–100 scale. For the other three, no completed manuscript was available. Their score cells are empty. A recorded 0.00 is a score.
* N, F, and E denote Idea Novelty, Code Fidelity, and Idea Effectiveness. P, M, and R denote problem, solution, and problem–solution relation novelty. N = 0.2P + 0.5M + 0.3R. The recorded N_eff adjusts N by the square root of F/100. T is the harmonic mean of N_eff, F, and E, with zero assigned if any component is zero.
* Review flags identify blocks separated by a vertical bar. Before/after counts appear only where the archived summary recorded requirement deduplication.

The scores retain the original displayed precision (scoring version 1.6.0). Recomputing them from rounded values can introduce rounding differences. These cases are separate from the 16 runs in the motivation study.

[aris_proposal.json](aris_proposal.json) is an English translation of the ARIS noisy-label learning proposal for the planning walkthrough. It contains the research idea and claims. Reassessing a proposal generates a plan, not the paper-level scores above. This collection does not redistribute the complete artifact packages.
