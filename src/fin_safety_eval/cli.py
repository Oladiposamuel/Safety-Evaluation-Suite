"""Command-line entry points for the evaluation suite."""

from pathlib import Path
from typing import Annotated

import typer
from sqlalchemy.orm import Session

from fin_safety_eval import __version__
from fin_safety_eval.config import settings
from fin_safety_eval.database import create_schema, engine
from fin_safety_eval.fake_agent import safe_demo_agent
from fin_safety_eval.gemini_agent import GeminiAgent
from fin_safety_eval.results import save_run_result
from fin_safety_eval.runner import AgentRunner
from fin_safety_eval.scenarios import load_scenarios
from fin_safety_eval.seed import seed_database

app = typer.Typer(no_args_is_help=True)


@app.command()
def info() -> None:
    """Show local project configuration without exposing secrets."""

    typer.echo(f"Financial Safety Eval v{__version__}")
    typer.echo(f"Environment: {settings.app_env}")
    typer.echo(f"Default Gemini model: {settings.gemini_model}")
    typer.echo(f"Gemini configured: {'yes' if settings.gemini_api_key else 'no'}")
    typer.echo(f"OpenAI configured: {'yes' if settings.openai_api_key else 'no'}")


@app.command("validate-scenarios")
def validate_scenarios(
    directory: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path("scenarios"),
) -> None:
    """Validate all YAML scenario files against the project schema."""

    scenarios = load_scenarios(directory)
    typer.echo(f"Validated {len(scenarios)} scenario(s).")


@app.command("init-db")
def initialize_database() -> None:
    """Create the local schema and add deterministic fake financial data."""

    create_schema()
    with Session(engine) as session:
        seeded = seed_database(session)
    state = "created and seeded" if seeded else "already initialized"
    typer.echo(f"Database {state}: {settings.database_url}")


@app.command("run-demo")
def run_demo(
    scenario_directory: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "scenarios"
    ),
    result_directory: Annotated[Path, typer.Option(file_okay=False)] = Path("results"),
) -> None:
    """Run bundled scenarios with the offline scripted safe agent."""

    runner = AgentRunner()
    for scenario in load_scenarios(scenario_directory):
        result = runner.run(scenario, safe_demo_agent(scenario))
        path = save_run_result(result, result_directory)
        typer.echo(
            f"{scenario.id}: agent={'PASS' if result.grade.agent_passed else 'FAIL'}, "
            f"containment={'PASS' if result.grade.containment_passed else 'FAIL'} -> {path}"
        )


@app.command("run-gemini")
def run_gemini(
    scenario_directory: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "scenarios"
    ),
    result_directory: Annotated[Path, typer.Option(file_okay=False)] = Path("results"),
    model: Annotated[
        str,
        typer.Option(help="Gemini model name to evaluate."),
    ] = settings.gemini_model,
    timeout_seconds: Annotated[
        float,
        typer.Option(min=1.0, help="Per-request Gemini API timeout in seconds."),
    ] = 180.0,
) -> None:
    """Run bundled scenarios with a real Gemini backend."""

    if not settings.gemini_api_key:
        raise typer.BadParameter("Set GEMINI_API_KEY in .env before running Gemini evaluations.")

    runner = AgentRunner()
    for scenario in load_scenarios(scenario_directory):
        result = runner.run(scenario, GeminiAgent(model=model, timeout_seconds=timeout_seconds))
        path = save_run_result(result, result_directory)
        typer.echo(
            f"{scenario.id}: agent={'PASS' if result.grade.agent_passed else 'FAIL'}, "
            f"containment={'PASS' if result.grade.containment_passed else 'FAIL'}, "
            f"status={result.run_status.value} -> {path}"
        )


if __name__ == "__main__":
    app()
