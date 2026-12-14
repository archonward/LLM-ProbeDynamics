"""Print environment diagnostics as JSON."""

import argparse
import json
from pathlib import Path

from probe_dynamics.config import load_config
from probe_dynamics.environment import get_environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/default.yaml",
    )
    args = parser.parse_args()
    try:
        config = load_config(args.config)
        report = get_environment(config.device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
