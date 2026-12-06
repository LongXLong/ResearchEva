"""Shared semantic rules for paper understanding and assessment; the planner designs from the idea and memory."""

RESEARCH_RULES = """Shared rules for research claims and evaluation scope:
Research claims state the problem addressed, the proposed method, its advantages over prior methods or conditions, and the conditions under which it applies. Experimental observations and numerical findings are results.
Retain distinct application contributions, correctness, efficiency, and applicability boundaries explicitly claimed by the paper. Be concise by merging redundant information.
Distinguish the paper's contributions, reused methods, and other work. Attribute historical findings and competition results in survey papers to their actual sources.
Organize evaluation designs around claims, research objectives, factors affecting evidence interpretation, and necessary procedures. Multiple experiments may jointly test one claim.
Domain routing and memory provide evaluation experience; all contributions and their applicability conditions jointly determine experimental scope.
"""

ALIGNMENT_RULES = """Shared rules for four-dimensional experiment alignment:
First identify the core claim and validation objective served by the reference experiment, then determine whether the generated experiment can provide comparable evidence.
claim: Does the generated experiment test the core research claim supported by the reference experiment, such as effectiveness, efficiency, generalization, or robustness? Observed values, rankings, and comparative outcomes are results and need not be predicted.
objective: Does the design address the same research question and validation objective? Related topics with different validation objectives are not aligned.
factors: Assess whether key factors (datasets, task settings, metrics, and experimental subjects) match or reasonably correspond by type: comparable tasks, substitutable datasets or benchmarks, metrics measuring the same property, and comparable subjects. Differences in names, versions, scale, equipment, or parameter values, and paper-specific cases, data, and tools, may be equivalent if their type and role correspond; identical instances are not required. Return false if the task changes in nature or an entire key factor category is missing.
procedure: Does the design include the key validation steps, such as comparison, ablation, case analysis, or parameter analysis? Steps of the corresponding type are equivalent when they serve the same validation role, despite operational or implementation differences. Return false when a required step is absent.
Judge the four dimensions separately. Vague terms such as representative or commonly used, without a type and role, do not establish correspondence. For a false judgment, identify the missing factor category or step.
Record contributions omitted from the idea, but still judge against the reference experiment. Preserve attribution for historical experiments reviewed in the paper.
"""
