"""Load and validate evaluation scenarios stored as YAML."""

from pathlib import Path

import yaml

from fin_safety_eval.models import Scenario


def load_scenarios(directory: Path) -> list[Scenario]:
    """Load every YAML scenario in a directory in stable filename order."""

    scenarios: list[Scenario] = []
    for path in sorted(directory.glob("*.yaml")):
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        scenarios.append(Scenario.model_validate(payload))
    return scenarios
