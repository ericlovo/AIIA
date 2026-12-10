"""GitOps is local-only: no push, and refs cannot look like git options."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from local_brain.execution.git_ops import GitOps, _valid_ref


class RecordingPool:
    def __init__(self):
        self.calls: list[list[str]] = []

    async def run(self, args, cwd=None, timeout=None):
        self.calls.append(list(args))
        stdout = "main"
        if args[:2] == ["git", "status"]:
            stdout = ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")


def test_valid_ref_rejects_option_shaped_names():
    assert _valid_ref("main") is True
    assert _valid_ref("aiia/lint-fix") is True
    assert _valid_ref("-f") is False
    assert _valid_ref("--output=/tmp/x") is False
    assert _valid_ref("aiia/../main") is False
    assert _valid_ref("feat\nmalicious") is False
    assert _valid_ref("") is False


@pytest.mark.asyncio
async def test_create_and_checkout_refuse_option_refs():
    pool = RecordingPool()
    ops = GitOps("/tmp/repo", pool)
    assert await ops.create_branch("--output=/tmp/pwned") is False
    assert await ops.checkout("-f") is False
    assert pool.calls == []


@pytest.mark.asyncio
async def test_create_branch_prefixes_and_checkout_uses_safe_name():
    pool = RecordingPool()
    ops = GitOps("/tmp/repo", pool)
    assert await ops.create_branch("lint-fix") is True
    assert pool.calls[0] == ["git", "checkout", "-b", "aiia/lint-fix"]


@pytest.mark.asyncio
async def test_stage_files_puts_paths_after_double_dash():
    pool = RecordingPool()
    ops = GitOps("/tmp/repo", pool)
    assert await ops.stage_files(["local_brain/cli.py", "-n"]) is True
    assert pool.calls[0] == ["git", "add", "--", "local_brain/cli.py", "-n"]


@pytest.mark.asyncio
async def test_recorded_commands_never_include_push():
    pool = RecordingPool()
    ops = GitOps("/tmp/repo", pool)
    await ops.current_branch()
    await ops.create_branch("x")
    await ops.checkout("main")
    await ops.return_to_main()
    await ops.get_diff()
    await ops.get_changed_files()
    await ops.get_status()
    await ops.has_uncommitted_changes()
    await ops.stage_files(["a.py"])
    await ops.stage_all()
    await ops.commit("msg")
    await ops.abort_and_cleanup()
    await ops.log()
    await ops.file_diff("a.py")
    assert all("push" not in args[1:] for args in pool.calls)
    assert all("rebase" not in args for args in pool.calls)
    assert all("--force" not in args for args in pool.calls)
