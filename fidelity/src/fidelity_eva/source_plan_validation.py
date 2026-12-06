"""Validate declared source children independently of their winning verdict."""


def validate_initial_source_plans(result, block, records):
    valid_owners, errors = set(), []
    known = {item.commitment_id for item in block.commitments}
    by_id = {record.get("batch_id"): record for record in records}
    plans = {plan.get("plan_id"): plan for plan in result.run_metadata.get("source_review_plans", [])
             if plan.get("block_id") == block.block_id and plan.get("phase") == "initial"}
    for identifier, plan in plans.items():
        owner = plan.get("commitment_id")
        label = f"execution source plan {identifier}"
        if not identifier or owner not in known:
            errors.append(label + ": unknown plan owner")
            continue
        declared = {task.get("task_id"): task for task in plan.get("tasks", [])}
        if None in declared or len(declared) != len(plan.get("tasks", [])):
            errors.append(label + ": invalid child task identities")
            continue
        blocked = {}
        for reason, key in (("complete_function_over_budget", "unsendable_component_ids"),
                            ("complete_source_unavailable", "unavailable_component_ids")):
            if plan.get(key):
                blocked[f"{identifier}::blocked::{reason}"] = set(plan[key])
        if plan.get("reason_code") == "review_context_over_budget":
            blocked[f"{identifier}::blocked::review_context_over_budget"] = set()
        actual = {record.get("batch_id") for record in records if record.get("source_plan_id") == identifier}
        if actual != set(declared) | set(blocked) or not actual:
            errors.append(label + ": missing or unexpected source child coverage")
            continue
        coverage = set()
        for task_id in actual:
            record = by_id[task_id]
            if record.get("target_commitment_ids") != [owner]:
                errors.append(label + ": child commitment ownership disagrees")
                continue
            if task_id in declared:
                task = declared[task_id]
                components = set(task.get("component_ids", []))
                if (components != set(record.get("candidate_component_ids", []))
                        or task.get("source_hashes") != record.get("source_hashes")
                        or task.get("body_hashes") != record.get("body_hashes")):
                    errors.append(label + ": child source identity disagrees")
            else:
                components = blocked[task_id]
                if components != set(record.get("deferred_required_component_ids", [])) or not record.get("source_blocker"):
                    errors.append(label + ": blocked source identity disagrees")
            coverage.update(components)
        required = set(plan.get("required_component_ids", []))
        # Report the two directions separately. A component the plan required but
        # no child covered is a real gap; a component covered without being
        # required is extra work, not a missing one. Collapsing them into one
        # "coverage disagrees" message made a benign over-cover indistinguishable
        # from a dropped component, and either way the run was invalidated.
        missing = required - coverage
        if missing:
            errors.append(label + f": required source coverage missing {len(missing)} component(s)")
        unexpected = coverage - required
        if unexpected:
            errors.append(label + f": source coverage includes {len(unexpected)} unrequired component(s)")
        valid_owners.add(owner)
    return valid_owners, errors
