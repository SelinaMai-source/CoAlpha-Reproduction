"""Plan bounded generations and separate execution completion from paper coverage."""

from .state import read
from .prompts import AGENTS

OPERATIONS = ("mutation", "crossover", "crossover_mutation")


def slots(parents, capacity, *, saturate=False):
    if not parents:
        return
    # The paper specifies a minimum number of generated children but no sparse-pool
    # mating rule. Rotate partners when reusing parents. No self-crossover.
    teams = capacity if saturate else len(parents)
    for i in range(teams):
        first = parents[i % len(parents)]
        for op in OPERATIONS:
            stride = 1 + (i // len(parents)) % max(1, len(parents) - 1)
            second = parents[(i + stride) % len(parents)]
            if op != "mutation" and first["factor_id"] == second["factor_id"]:
                continue
            yield i, op, first, second


def audit(out, cfg, pool):
    initial = out / "generations/initial.json"
    seed = read(initial) if initial.exists() else {}
    records = [
        read(x)
        for x in sorted((out / "generations").glob("*.json"))
        if x.name != "initial.json"
    ]
    expected_leaders = len(cfg.get("leaders") or []) or (
        len(AGENTS) if cfg.get("hierarchy", True) else 1
    )
    expected = expected_leaders * cfg.get("generations", 0) if cfg.get("evolution", True) else 0
    deficient = [r for r in records if r.get("fill_status") != "FULL"]
    bad_feedback = sum(
        read(x)["status"] != "VERIFIED_MODEL_ANALYSIS"
        for x in (out / "feedback").glob("*.json")
    )
    faults = []
    if seed.get("bound_count", 0) < cfg.get("initial", 0):
        faults.append("INITIAL_UNDERFILLED")
    if expected != len(records):
        faults.append("GENERATION_COUNT")
    if deficient:
        faults.append("CHILDREN_UNDERFILLED")
    if len(pool) < cfg.get("pool_size", 0):
        faults.append("POOL_UNDERFILLED")
    if bad_feedback and cfg.get("adaptive", True):
        faults.append("FEEDBACK_UNVERIFIED")
    return dict(
        expected_generations=expected,
        recorded_generations=len(records),
        underfilled_generations=len(deficient),
        invalid_feedback_groups=bad_feedback,
        initial_bound=seed.get("bound_count", 0),
        actual_frozen=len(pool),
        planned_children=3 * cfg.get("parent_pool", 0) * expected,
        generated_children=sum(r.get("generated_children", 0) for r in records),
        evaluated_children=sum(r.get("realized_evolution_children", 0) for r in records),
        deviations=faults,
    )
