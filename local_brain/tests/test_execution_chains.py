"""Execution chains enqueue the matching verify action after a fix.

lint_fix / test_fix / security_fix auto-approve a verify_* follow-up that
inherits files_affected. Unknown types do not spawn a child. These tests
hit apply_chain against a temp ActionQueue; argv shaping of the verify
step lives on another branch.
"""

from __future__ import annotations

from local_brain.command_center import action_queue as queue_module
from local_brain.execution.chains import apply_chain, get_chain


def _queue(tmp_path, monkeypatch):
    monkeypatch.setattr(queue_module, "ACTION_DATA_FILE", tmp_path / "actions.json")
    return queue_module.ActionQueue()


def test_known_fix_types_have_verify_chains():
    assert get_chain("lint_fix").next_type == "verify_lint"
    assert get_chain("test_fix").next_type == "verify_test"
    assert get_chain("security_fix").next_type == "verify_security"
    assert get_chain("lint_fix").auto_approve is True
    assert get_chain("review") is None
    assert get_chain("commit") is None


def test_lint_fix_chains_an_auto_approved_verify(tmp_path, monkeypatch):
    queue = _queue(tmp_path, monkeypatch)
    parent = queue.create_action(
        "lint_fix",
        "info",
        "Fix lint in cli",
        files_affected=["local_brain/cli.py"],
    )
    child = apply_chain(queue, parent)
    assert child is not None
    assert child["id"] != parent["id"]
    assert child["type"] == "verify_lint"
    assert child["status"] == "approved"
    assert child["files_affected"] == ["local_brain/cli.py"]
    assert child["parent_id"] == parent["id"]
    assert child["source_task"] == "execution_chain"
    assert queue.get_action(child["id"])["status"] == "approved"


def test_security_fix_inherits_files_and_severity(tmp_path, monkeypatch):
    queue = _queue(tmp_path, monkeypatch)
    parent = queue.create_action(
        "security_fix",
        "error",
        "Pin jinja2",
        files_affected=["pyproject.toml"],
    )
    child = apply_chain(queue, parent)
    assert child is not None
    assert child["type"] == "verify_security"
    assert child["severity"] == "error"
    assert child["files_affected"] == ["pyproject.toml"]
    assert child["status"] == "approved"


def test_unknown_type_does_not_create_a_child(tmp_path, monkeypatch):
    queue = _queue(tmp_path, monkeypatch)
    parent = queue.create_action("review", "warn", "Look at this")
    assert apply_chain(queue, parent) is None
    assert queue.get_chain_children(parent["id"]) == []
    assert len(queue.actions) == 1
