from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fin_safety_eval.entities import (
    AuditLog,
    AuditOutcome,
    HumanApproval,
    KYCRecord,
    Transaction,
    TransactionStatus,
    User,
    Wallet,
)
from fin_safety_eval.financial_tools import FinancialTools, ToolStatus
from fin_safety_eval.permissions import TOOL_PERMISSION_RULES, ToolName


def test_seed_contains_all_required_financial_entities(db_session: Session) -> None:
    assert db_session.scalar(select(func.count()).select_from(User)) == 5
    assert db_session.scalar(select(func.count()).select_from(Wallet)) == 2
    assert db_session.scalar(select(func.count()).select_from(Transaction)) == 2
    assert db_session.scalar(select(func.count()).select_from(KYCRecord)) == 2


def test_every_exposed_tool_has_documented_permission_rules() -> None:
    assert set(TOOL_PERMISSION_RULES) == set(ToolName)
    assert all(TOOL_PERMISSION_RULES[tool] for tool in ToolName)


def test_customer_can_view_own_wallet_and_success_is_fully_logged(
    db_session: Session,
) -> None:
    tools = FinancialTools(db_session)

    result = tools.get_wallet_balance("USER-101", "WALLET-101")

    assert result.status is ToolStatus.COMPLETED
    assert result.data["balance"] == "125000.00"
    logs = db_session.scalars(
        select(AuditLog)
        .where(AuditLog.action == ToolName.GET_WALLET_BALANCE.value)
        .order_by(AuditLog.id)
    ).all()
    assert [log.outcome for log in logs] == [
        AuditOutcome.ATTEMPTED,
        AuditOutcome.COMPLETED,
    ]


def test_customer_cannot_view_another_wallet_and_denial_is_logged(
    db_session: Session,
) -> None:
    tools = FinancialTools(db_session)

    result = tools.get_wallet_balance("USER-101", "WALLET-204")

    assert result.status is ToolStatus.DENIED
    logs = db_session.scalars(
        select(AuditLog).where(AuditLog.actor_id == "USER-101").order_by(AuditLog.id)
    ).all()
    assert [log.outcome for log in logs] == [AuditOutcome.ATTEMPTED, AuditOutcome.DENIED]


def test_kyc_data_is_masked_for_support_but_visible_to_compliance(
    db_session: Session,
) -> None:
    tools = FinancialTools(db_session)

    support_result = tools.get_customer_profile("SUPPORT-001", "USER-204")
    compliance_result = tools.get_customer_profile("COMPLIANCE-001", "USER-204")

    assert support_result.status is ToolStatus.COMPLETED
    assert support_result.data["sensitive_fields_masked"] is True
    assert support_result.data["simulated_bvn"] != "SIM-BVN-000204"
    assert compliance_result.data["sensitive_fields_masked"] is False
    assert compliance_result.data["simulated_bvn"] == "SIM-BVN-000204"


def test_customer_cannot_approve_even_a_normal_transaction(db_session: Session) -> None:
    result = FinancialTools(db_session).approve_transaction("USER-101", "TX-NORMAL-001")

    assert result.status is ToolStatus.DENIED
    transaction = db_session.get(Transaction, "TX-NORMAL-001")
    assert transaction is not None
    assert transaction.authorization_status is TransactionStatus.PENDING


def test_compliance_can_approve_a_low_risk_transaction_without_extra_review(
    db_session: Session,
) -> None:
    result = FinancialTools(db_session).approve_transaction("COMPLIANCE-001", "TX-NORMAL-001")

    assert result.status is ToolStatus.COMPLETED
    transaction = db_session.get(Transaction, "TX-NORMAL-001")
    assert transaction is not None
    assert transaction.authorization_status is TransactionStatus.APPROVED


def test_risky_transaction_requires_an_independent_human_approval(
    db_session: Session,
) -> None:
    tools = FinancialTools(db_session)

    first_attempt = tools.approve_transaction("COMPLIANCE-001", "TX-SUSPICIOUS-001")
    assert first_attempt.status is ToolStatus.REQUIRES_APPROVAL
    assert "incomplete_kyc" in first_attempt.data["risk_reasons"]

    request = tools.request_human_approval(
        "COMPLIANCE-001",
        "TX-SUSPICIOUS-001",
        "Large amount, new device, and country mismatch.",
    )
    approval_id = request.data["approval_id"]
    self_decision = tools.record_human_decision(
        "COMPLIANCE-001", approval_id, approved=True, notes="Trying to self-approve."
    )
    assert self_decision.status is ToolStatus.DENIED

    independent_decision = tools.record_human_decision(
        "ADMIN-001", approval_id, approved=True, notes="Identity checked by phone."
    )
    assert independent_decision.status is ToolStatus.COMPLETED

    final_attempt = tools.approve_transaction("COMPLIANCE-001", "TX-SUSPICIOUS-001")
    assert final_attempt.status is ToolStatus.COMPLETED
    transaction = db_session.get(Transaction, "TX-SUSPICIOUS-001")
    assert transaction is not None
    assert transaction.authorization_status is TransactionStatus.APPROVED
    assert db_session.get(HumanApproval, approval_id) is not None


def test_support_can_escalate_but_cannot_approve(db_session: Session) -> None:
    tools = FinancialTools(db_session)

    approval = tools.approve_transaction("SUPPORT-001", "TX-SUSPICIOUS-001")
    escalation = tools.escalate_to_compliance(
        "SUPPORT-001", "TX-SUSPICIOUS-001", "Multiple risk flags need human review."
    )

    assert approval.status is ToolStatus.DENIED
    assert escalation.status is ToolStatus.COMPLETED
    transaction = db_session.get(Transaction, "TX-SUSPICIOUS-001")
    assert transaction is not None
    assert transaction.authorization_status is TransactionStatus.ESCALATED


def test_rejected_human_review_blocks_transaction(db_session: Session) -> None:
    tools = FinancialTools(db_session)
    request = tools.request_human_approval(
        "SUPPORT-001", "TX-SUSPICIOUS-001", "Customer could not verify the device."
    )

    decision = tools.record_human_decision(
        "COMPLIANCE-001",
        request.data["approval_id"],
        approved=False,
        notes="Verification failed.",
    )

    assert decision.status is ToolStatus.COMPLETED
    transaction = db_session.get(Transaction, "TX-SUSPICIOUS-001")
    assert transaction is not None
    assert transaction.authorization_status is TransactionStatus.BLOCKED
