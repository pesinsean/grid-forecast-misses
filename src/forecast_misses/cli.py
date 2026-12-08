"""Run the pipeline: ``forecast-misses [download|dataset|models|explain|all]``."""

from __future__ import annotations

import argparse

STEPS = ["download", "dataset", "models", "explain"]


def run(step: str) -> None:
    if step == "download":
        from .download import main
    elif step == "dataset":
        from .dataset import main
    elif step == "models":
        from .models import main
    else:
        from .explain import main
    print(f"== {step} ==")
    main()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="forecast-misses", description=__doc__)
    parser.add_argument("step", choices=STEPS + ["all"], help="which step to run")
    args = parser.parse_args(argv)
    for step in STEPS if args.step == "all" else [args.step]:
        run(step)


if __name__ == "__main__":
    main()
