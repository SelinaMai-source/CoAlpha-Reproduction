"""Local evidence inventory. Never discovers models or submits inference."""

import csv
from collections import Counter
from .contracts import framework_identity
from .llm import _env, settings
from .paper import data_files, dataset_spec, checked_account_provider
from .prompts import AGENTS
from .state import Blocked, read


def inspect(root):
    with (root / "docs/reproduction_matrix.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    result = {
        "classification": "OFFLINE_INVENTORY",
        "network_calls": 0,
        "framework": framework_identity(root),
        "matrix_rows": len(rows),
        "row_kinds": dict(Counter(r["kind"] for r in rows)),
        "qlib_python_present": (root / ".local/qlib-env/bin/python").is_file(),
        "profiles": {},
    }
    for profile, cfg in read(root / "configs/profiles.json").items():
        leaders = len(cfg.get("leaders", AGENTS))
        item = {
            "leaders": leaders,
            "max_transport_attempts": cfg["max_transport_attempts"],
            "selection_mode": cfg["selection_mode"],
            "use_mi": cfg["use_mi"],
            "generations": cfg["generations"],
            "planned_children_per_search": 3
            * cfg["parent_pool"]
            * leaders
            * cfg["generations"],
            "initial_proposals": cfg["initial"],
            "required_frozen": cfg["pool_size"],
            "data": {},
        }
        result["profiles"][profile] = item
        try:
            if profile == "paper_reference":
                values, _ = _env(root / ".env.local")
                item["model"] = cfg["model"]
                if not values.get("COALPHA_REFERENCE_BASE_URL"):
                    raise Blocked("BLOCKED_MODEL", "Missing reference service")
            else:
                client = settings(root, "paper", discover=False)
                item["model"] = client.config.model
                item["unresolved_requests"] = client.ledger.uncertainty()
            item["model_status"] = "CONFIGURED_UNPROBED"
        except Blocked as error:
            item["model_status"] = error.status
        for dataset in sorted({r["dataset"] for r in rows}):
            try:
                _, _, info = data_files(root, profile, dataset)
                checked_account_provider(info, dataset_spec(root, dataset))
                item["data"][dataset] = {
                    "status": "HASH_VERIFIED",
                    "source": "DECLARED_EXACT"
                    if info.get("exact_source_asserted")
                    else "SUBSTITUTE",
                    "bars_sha256": info["bars_sha256"],
                }
            except Blocked as error:
                item["data"][dataset] = {"status": error.status}
            except (OSError, KeyError, ValueError):
                item["data"][dataset] = {"status": "INVALID_SNAPSHOT"}
    return result
