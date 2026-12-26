"""Separate proposal, validation, and outcome-free replay phases."""

import argparse

from coalpha.state import lock

from .mine import WORK, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("check", "generate", "freeze", "export"))
    args = parser.parse_args()
    with lock(WORK / "run.lock"):
        if args.phase in ("check", "generate"):
            run(args.phase == "check")
        elif args.phase == "freeze":
            from .score import freeze_results

            freeze_results()
        else:
            from .publish import export

            export()


if __name__ == "__main__":
    main()
