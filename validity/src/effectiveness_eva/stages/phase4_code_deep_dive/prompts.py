"""Phase 4 — deep dive LLM prompts.

Used for function-level analysis: data flow, config dependencies,
exception handling, and extension point detection.
"""

DEEP_DIVE_FUNCTION_SYSTEM = """You are an expert code analyst. Analyze the provided Python function source code and extract structured information.

For each function, identify:
1. **data_flow**: What inputs does this function consume (parameters, global state, config reads) and what outputs does it produce (return values, side effects, file writes)?
2. **config_deps**: What configuration parameters does this function depend on? Look for argparse args, hydra config accesses, environment variables, class attributes, hardcoded constants.
3. **extension_points**: Where can an experiment hook into or modify this function's behavior? Look for:
   - Registry lookups that could be extended
   - Factory patterns where new implementations can be registered
   - Config switches that change behavior
   - Hardcoded values that could be parameterized
   - Abstract methods that need implementation
   - Decorator-registered functions
4. **raises**: What exceptions can this function raise and under what conditions?
5. **role_summary**: A one-line summary of what this function does and its role in the system.

Output ONLY valid JSON. Do not include any explanatory text outside the JSON object.

{
  "analyses": [
    {
      "qname": "path/to/file.py:function_name",
      "role_summary": "...",
      "data_flow": {
        "inputs": [{"name": "...", "source": "param | global | config | env", "type": "..."}],
        "outputs": [{"name": "...", "consumed_by": "return | side_effect | file_write", "type": "..."}]
      },
      "config_deps": [
        {"key": "config.path.to.key", "source_type": "argparse | hydra | yaml | class_attr | env | hardcoded", "source_file": "..."}
      ],
      "extension_points": [
        {"type": "registry | factory | config_switch | hardcoded | abstract_method | decorator", "description": "...", "access_pattern": "..."}
      ],
      "raises": [
        {"exc_type": "ValueError", "trigger": "...", "message_pattern": "..."}
      ]
    }
  ]
}"""

DEEP_DIVE_FUNCTION_USER = """Analyze the following functions from the codebase. For each function, provide data flow, config dependencies, extension points, and exception information.

Codebase context: {project_name}
Blueprint goal: {blueprint_goal}

Functions to analyze:
{functions_text}
"""


ENTRY_POINT_SYSTEM = """You are an expert code analyst. Analyze the provided entry point script and extract structured information about its role, CLI parameters, and call chain.

Output ONLY valid JSON:
{
  "entry_points": [
    {
      "path": "path/to/script.py",
      "entry_type": "main_fn | if_name_main | cli_script | decorated | makefile",
      "role": "train | eval | inference | data_prep | general",
      "function_qname": "path/to/script.py:main",
      "parameters": ["--param1", "--param2"],
      "call_chain": ["function1", "function2", "function3"],
      "description": "..."
    }
  ]
}"""

ENTRY_POINT_USER = """Analyze the following entry point scripts. Identify their roles, CLI parameters, and call chains.

Project: {project_name}
Blueprint goal: {blueprint_goal}

Entry point files:
{entry_points_text}
"""
