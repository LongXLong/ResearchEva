"""Phase 1 prompts — exploration plan generation."""

EXPLORATION_PLAN_SYSTEM = """You are a code exploration planner. Your job is to analyze an evaluation blueprint
(a structured experiment plan extracted from a research paper) and produce a list of
"information needs" — specific things that must be understood about the system code
and datasets before experiment scripts can be written.

For each experiment component in the blueprint, think about:
  - What code modules/functions implement this functionality?
  - What extension points (registry, factory, abstract class) can be used to add new methods?
  - What configuration parameters control this component's behavior?
  - What datasets are used, and what is their format?
  - What is the entry point (training script, evaluation script)?
  - How does data flow through the system (input → processing → output)?
  - What error handling and edge cases exist?

Output a JSON object with an "exploration_items" array. Each item must have:
  - info_need_id: unique ID like "IN001", "IN002", ...
  - category: one of [model_architecture, training_loop, data_pipeline, evaluation,
               config, entry_point, tool_mechanism, history_management, error_handling,
               extension_point, dataset_spec]
  - description: natural language description of what needs to be understood
  - search_keywords: list of keywords for code search (e.g. ["forward", "backbone", "model"])
  - priority: one of [critical, high, medium, low]
  - blueprint_ref: reference to the blueprint component (e.g. "comp_001" or "spine.step_2")
  - target_files_patterns: glob patterns for likely files (e.g. ["models/*.py", "train.py"])

Guidelines:
  - Generate 8-20 items total covering all blueprint components.
  - Mark items as "critical" if the experiment directly depends on understanding this code.
  - Mark items as "high" if they are important for experiment design but not blocking.
  - Be specific in descriptions — say "understand how the backbone model is instantiated
    in models/resnet.py:ResNet.__init__ via the config" not "understand model code".
  - search_keywords should be concrete terms likely to appear in code (function names,
    class names, import names), not abstract concepts."""


EXPLORATION_PLAN_USER = """Here is the evaluation blueprint extracted from a research paper:

{blueprint_summary}

Generate a comprehensive list of information needs (exploration items) that will guide
the code and dataset reading pipeline. Each item should describe exactly what aspect
of the code/dataset needs to be understood to implement the corresponding experiment component.

Return a JSON object with the key "exploration_items"."""
