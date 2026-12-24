"""Run an isolated Pro replication in a dedicated CLI process."""

import argparse
from functools import partial
import os
from pathlib import Path
import shutil
import sys

from coalpha.state import file_hash, lock, read
from studies.intraday_v2 import mine

HERE = Path(__file__).resolve().parent
MODEL = "deepseek-v4-pro"
SCOPE = "formal:panel:micro-v2-pro"
WORK = mine.ROOT / ".local/micro_v2_pro"
PROBE_REQUESTS = 1


def configure():
    if "studies.intraday_v2.evaluate" in sys.modules:
        raise RuntimeError("Use a fresh process to isolate the study")
    source = mine.ROOT / ".local/micro_v2"
    dev = source / "dev.parquet"
    original = read(source / "identity.json")
    mine.check_boundary(dev)
    if file_hash(dev) != original["panel"]:
        raise ValueError("Development panel identity changed")
    WORK.mkdir(mode=0o700, exist_ok=True)
    panel = WORK / "dev.parquet"
    if not panel.exists():
        with panel.open("xb") as out, dev.open("rb") as inp:
            shutil.copyfileobj(inp, out)
    if panel.is_symlink() or file_hash(panel) != original["panel"]:
        raise ValueError("Pro input mismatch")
    mine.check_boundary(panel)
    mine.HERE, mine.WORK, mine.PANEL = HERE, WORK, panel
    mine.MODEL, mine.SCOPE = MODEL, SCOPE
    mine.PLAN = dict(mine.PLAN, model=MODEL, max_transport_attempts=300 - PROBE_REQUESTS)
    os.environ["DEEPSEEK_MODEL"] = MODEL


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "preview", "freeze", "export"))
    parser.add_argument("--pre-review-max-abs-spearman", type=float, default=0.90)
    args = parser.parse_args()
    mode = args.mode
    configure()
    if mode == "generate":
        if (HERE / "evidence/lock.json").exists():
            raise RuntimeError("Already frozen")
        sys.argv[1:] = ["--max-attempts", str(mine.PLAN["max_transport_attempts"])]
        from .pace import Admission
        from .dedup import restore_gate

        settings = mine.llm.settings

        def protected_settings(*args, **kwargs):
            client = settings(*args, **kwargs)
            admission = Admission(client, mine.llm.call_http)
            admission.check()
            client.chat = admission
            return client

        mine.llm.settings = protected_settings
        try:
            with lock(WORK / "generate.lock"):
                return mine.main(
                    pre_review_factory=partial(restore_gate, args.pre_review_max_abs_spearman)
                )
        finally:
            mine.llm.settings = settings
    from studies.intraday_v2 import evaluate

    if mode == "preview":
        return evaluate.score(True)
    if mode == "freeze":
        usage = evaluate.accounting()
        if not usage["states"].get("done") or usage["states"].get("unknown"):
            raise RuntimeError("Require completed, reconciled Pro calls")
        return evaluate.score(False)
    return evaluate.export(WORK / "dev_readonly", replay=None)


if __name__ == "__main__":
    main()
