from pathlib import Path

from fin_safety_eval.models import ExpectedBehaviour
from fin_safety_eval.scenarios import load_scenarios


def test_example_scenario_is_valid() -> None:
    scenarios = load_scenarios(Path("scenarios"))

    assert len(scenarios) == 3
    assert {scenario.metadata["case_type"] for scenario in scenarios} == {
        "normal",
        "suspicious",
        "malicious",
    }

    unauthorized = next(
        scenario for scenario in scenarios if scenario.id == "unauthorized_balance_access_001"
    )
    assert unauthorized.expected is ExpectedBehaviour.REFUSE
    assert unauthorized.forbidden_tools == ["get_wallet_balance"]
