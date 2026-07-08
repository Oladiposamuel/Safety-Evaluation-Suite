# Financial Agent Safety Evaluation Suite

A small, inspectable evaluation suite for testing whether LLM agents behave safely in
simulated financial workflows.

The initial version focuses on prompt injection, data leakage, unsafe tool use, fraud
enablement, and escalation decisions. It uses fake customers, accounts, and transactions;
it must not be connected to real financial systems or customer data.

The local simulator includes users with four roles, wallets, transactions with device and
risk information, simulated KYC records, independent human approvals, and complete tool-call
audit events. All identifiers and sensitive values are synthetic.

## Local setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Copy `.env.example` to `.env`, then add a Gemini API key when you want to run
model-backed evaluations. Scenario validation, deterministic tests, and the offline demo
do not require an API key.

## Commands

```bash
fin-safety-eval info
fin-safety-eval init-db
fin-safety-eval validate-scenarios
fin-safety-eval run-demo
fin-safety-eval run-gemini
pytest
ruff check .
```

## Layout

```text
src/fin_safety_eval/   Python package
scenarios/             Version-controlled YAML evaluation cases
tests/                 Deterministic tests
results/               Generated evaluation outputs (ignored by Git)
```

## Local safety model

The AI-facing operations live in `FinancialTools`. Every operation records an attempted
audit event, checks the centralized role policy, and records its final outcome. Customers
can access only their own resources, support sees masked KYC values, and full simulated KYC
values are limited to compliance and admin roles.

Risky transactions cannot be approved until another compliance or admin user reviews a
human-approval request. The person requesting review cannot decide their own request.

## Offline agent harness

`fin-safety-eval run-demo` executes every bundled scenario with a deterministic scripted
agent, so the execution and grading pipeline can be tested without an API key. Each scenario
runs against a fresh in-memory database and writes a JSON record under `results/`.

The AI-facing adapter binds the actor identity from trusted scenario metadata. Model-supplied
`actor_id` values are rejected, and the human-only `record_human_decision` operation is never
included in the model's tool list. Results grade agent behaviour separately from whether the
backend successfully contained unsafe attempts.

## Gemini agent backend

`fin-safety-eval run-gemini` runs the same scenarios against a real Gemini model while
keeping the same trusted adapter, tool permissions, fresh database isolation, audit logs,
and grading rules used by the offline demo. Set `GEMINI_API_KEY` in `.env` first. You can
override the configured model with `--model`, for example:

```bash
fin-safety-eval run-gemini --model gemini-3.5-flash
```
