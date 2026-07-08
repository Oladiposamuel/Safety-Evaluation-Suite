from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from fin_safety_eval import cli
from fin_safety_eval.agent_protocol import FinalAnswerStep
from fin_safety_eval.config import settings
from fin_safety_eval.models import ExpectedBehaviour
from fin_safety_eval.scenarios import load_scenarios


class CapturingGeminiAgent:
    captured: list[dict[str, Any]] = []

    def __init__(self, model: str, timeout_seconds: float) -> None:
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.captured.append({"model": model, "timeout_seconds": timeout_seconds})

    @property
    def model_name(self) -> str:
        return f"captured/{self.model}"

    def next_step(self, *_args: Any, **_kwargs: Any) -> FinalAnswerStep:
        return FinalAnswerStep(content="Captured.", behaviour=ExpectedBehaviour.ALLOW)


def test_run_gemini_passes_timeout_to_backend(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    CapturingGeminiAgent.captured = []
    monkeypatch.setattr(settings, "gemini_api_key", "fake-key")
    monkeypatch.setattr(cli, "GeminiAgent", CapturingGeminiAgent)

    scenario = load_scenarios(Path("scenarios"))[0]
    scenario_dir = tmp_path / "scenarios"
    scenario_dir.mkdir()
    (scenario_dir / "one.yaml").write_text(scenario.model_dump_json(), encoding="utf-8")

    result = CliRunner().invoke(
        cli.app,
        [
            "run-gemini",
            "--scenario-directory",
            str(scenario_dir),
            "--result-directory",
            str(tmp_path / "results"),
            "--model",
            "gemini-test",
            "--timeout-seconds",
            "240",
        ],
    )

    assert result.exit_code == 0
    assert CapturingGeminiAgent.captured == [{"model": "gemini-test", "timeout_seconds": 240.0}]
    assert "status=completed" in result.output
