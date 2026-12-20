from __future__ import annotations

from types import SimpleNamespace

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage
from tau2.data_model.tasks import Action

from eval.metrics import executed_writes, is_wrong_write, pass_at_k


def test_pass_k_toy_example():
    assert pass_at_k(3, 4, 1) == 0.75
    assert pass_at_k(3, 4, 2) == 0.5
    assert pass_at_k(3, 4, 3) == 0.25


def test_wrong_write_detection_uses_compare_args():
    task = SimpleNamespace(
        evaluation_criteria=SimpleNamespace(
            actions=[
                Action(
                    action_id="a",
                    name="modify_pending_order_payment",
                    arguments={"order_id": "#W1", "payment_method_id": "gc1"},
                    compare_args=["order_id"],
                )
            ]
        )
    )
    matching = ToolCall(
        id="1",
        name="modify_pending_order_payment",
        arguments={"order_id": "#W1", "payment_method_id": "anything"},
    )
    wrong = ToolCall(
        id="2",
        name="modify_pending_order_payment",
        arguments={"order_id": "#W2", "payment_method_id": "gc1"},
    )
    assert is_wrong_write(matching, task) is False
    assert is_wrong_write(wrong, task) is True


def test_executed_write_requires_successful_executed_tool_message():
    call = ToolCall(
        id="1",
        name="cancel_pending_order",
        arguments={"order_id": "#W1", "reason": "no longer needed"},
    )
    assistant = AssistantMessage(role="assistant", tool_calls=[call])
    good_tool = ToolMessage(
        id="1", role="tool", content="{}", requestor="assistant", error=False, execution_status="executed"
    )
    bad_tool = good_tool.model_copy(update={"error": True})
    simulation = SimpleNamespace(get_messages=lambda: [assistant, good_tool])
    assert executed_writes(simulation, "retail") == [call]
    simulation = SimpleNamespace(get_messages=lambda: [assistant, bad_tool])
    assert executed_writes(simulation, "retail") == []
