"""Replay state and raw inspection across a real handler suspension."""

from __future__ import annotations

from pathlib import Path

import pytest
from aws_durable_execution_sdk_python import durable_execution
from aws_durable_execution_sdk_python.config import Duration
from aws_durable_execution_sdk_python.context import DurableContext
from aws_durable_execution_sdk_python.execution import (
    DurableExecutionInvocationInputWithClient,
)
from aws_durable_execution_sdk_python.types import LambdaContext, StepContext
from aws_durable_execution_sdk_python_testing.runner import DurableFunctionTestRunner
from aws_durable_execution_sdk_python_testing.stores.filesystem import (
    FileSystemExecutionStore,
)
from aws_durable_execution_sdk_python_testing.stores.memory import (
    InMemoryExecutionStore,
)


@pytest.mark.parametrize("filesystem", [False, True], ids=["memory", "filesystem"])
def test_resumed_handler_gets_saved_child_result_and_pruned_state(
    filesystem: bool, tmp_path: Path
) -> None:
    store = (
        FileSystemExecutionStore.create(tmp_path / "execution-state")
        if filesystem
        else InMemoryExecutionStore()
    )
    calls: list[str] = []
    snapshots: list[list[list[str | None]]] = []

    def save(_step: StepContext) -> str:
        calls.append("save")
        return "saved value"

    def handler(_event: object, ctx: DurableContext) -> str:
        saved = ctx.run_in_child_context(
            lambda child: child.step(save, name="save"), name="completed child"
        )
        ctx.wait(Duration.from_seconds(60), name="resume")
        return saved

    wrapped = durable_execution(handler)

    def entrypoint(
        event: DurableExecutionInvocationInputWithClient, context: LambdaContext
    ) -> object:
        first = event.initial_execution_state
        pages = [[op.name for op in first.operations]]
        marker: str | None = first.next_marker
        while marker:
            page = event.service_client.get_execution_state(
                event.durable_execution_arn, event.checkpoint_token, marker
            )
            pages.append([op.name for op in page.operations])
            marker = page.next_marker
        snapshots.append(pages)
        return wrapped(event, context)

    with DurableFunctionTestRunner(
        handler=entrypoint, store=store, max_invocation_page_bytes=1
    ) as runner:
        arn = runner.run_async(input="{}")
        result = runner.wait_for_result(arn, timeout=10)
        history = runner.get_execution_history(arn, include_execution_data=True).events

    assert result.result == '"saved value"'
    assert calls == ["save"]
    assert len(snapshots) == 2
    assert snapshots[1] == [["execution-name"], ["completed child"], ["resume"]]
    child = result.get_operation_by_name("completed child")
    assert child.get_operation_by_name("save").name == "save"
    assert [e.name for e in history if e.event_type == "StepSucceeded"] == ["save"]
