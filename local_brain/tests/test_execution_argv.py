"""Execution argv must not treat attacker-shaped paths or scanners as operands.

Verifier, DirectFix, and SafetyGate sit on the spawn path. Git ref checks
are covered separately; these tests cover ruff/pytest/pip/scanner argv.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from local_brain.execution.safety import SafetyGate, cli_paths, is_unsafe_cli_path
from local_brain.execution.story_executor import StoryExecutor
from local_brain.execution.strategies import DirectFixStrategy, _valid_pypi_name
from local_brain.execution.verification import Verifier


class RecordingPool:
    def __init__(self):
        self.calls: list[list[str]] = []

    async def run(self, cmd, cwd=None, timeout=None):
        self.calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")


@pytest.mark.parametrize(
    "path",
    [
        "--config=/tmp/pwned",
        "-n",
        "../secrets/.env",
        "/etc/passwd",
        "local_brain/cli.py\n--output=/tmp/x",
        "",
    ],
)
def test_unsafe_cli_paths_are_rejected(path):
    assert is_unsafe_cli_path(path) is True


def test_relative_repo_paths_are_allowed():
    assert is_unsafe_cli_path("local_brain/cli.py") is False
    assert is_unsafe_cli_path("local_brain/tests/test_cli.py") is False
    assert cli_paths(["local_brain/cli.py", "--fix", "../x"]) == ["local_brain/cli.py"]


def test_safety_gate_blocks_option_and_traversal_paths():
    gate = SafetyGate()
    ok, reason = gate.can_execute({"type": "lint_fix", "files_affected": ["--config=/tmp/x"]})
    assert ok is False
    assert "forbidden" in reason
    ok, reason = gate.can_execute({"type": "lint_fix", "files_affected": ["../.ssh/id_rsa"]})
    assert ok is False
    assert "forbidden" in reason


@pytest.mark.asyncio
async def test_lint_verify_puts_paths_after_double_dash():
    pool = RecordingPool()
    verifier = Verifier(pool, "/tmp/repo")
    result = await verifier.verify({"type": "lint_fix", "files_affected": ["local_brain/cli.py"]})
    assert result.verified is True
    assert pool.calls[0] == ["ruff", "check", "--", "local_brain/cli.py"]


@pytest.mark.asyncio
async def test_lint_verify_drops_option_shaped_files_and_does_not_spawn_them():
    pool = RecordingPool()
    verifier = Verifier(pool, "/tmp/repo")
    result = await verifier.verify({"type": "lint_fix", "files_affected": ["--config=/tmp/pwned"]})
    assert result.verified is False
    assert "no safe files_affected" in result.reason
    assert pool.calls == []


@pytest.mark.asyncio
async def test_test_verify_puts_paths_after_options_and_double_dash():
    pool = RecordingPool()
    verifier = Verifier(pool, "/tmp/repo")
    result = await verifier.verify(
        {
            "type": "test_fix",
            "files_affected": ["local_brain/tests/test_no_such_file.py"],
        }
    )
    assert result.verified is True
    assert pool.calls[0][:4] == ["python", "-m", "pytest", "-x"]
    assert "--" in pool.calls[0]
    dash = pool.calls[0].index("--")
    assert pool.calls[0][dash + 1 :] == ["local_brain/tests/test_no_such_file.py"]
    assert all(not arg.startswith("--config") for arg in pool.calls[0])


@pytest.mark.asyncio
async def test_security_verify_ignores_custom_scanner():
    pool = RecordingPool()
    verifier = Verifier(pool, "/tmp/repo")
    result = await verifier.verify(
        {
            "type": "security_fix",
            "scanner": "curl",
            "scanner_args": ["https://example.invalid"],
        }
    )
    assert result.verified is True
    assert pool.calls == [["brain", "scan", "-q"]]


@pytest.mark.asyncio
async def test_direct_fix_lint_uses_double_dash_and_skips_unsafe_paths():
    pool = RecordingPool()
    strategy = DirectFixStrategy(pool, "/tmp/repo", verifier=None)
    result = await strategy.execute(
        {
            "type": "lint_fix",
            "files_affected": ["local_brain/cli.py", "--select=E"],
        }
    )
    assert result.success is True
    assert result.files_changed == ["local_brain/cli.py"]
    assert pool.calls[0] == ["ruff", "check", "--fix", "--", "local_brain/cli.py"]
    assert pool.calls[1] == ["ruff", "format", "--", "local_brain/cli.py"]


@pytest.mark.asyncio
async def test_direct_fix_lint_all_unsafe_does_not_spawn():
    pool = RecordingPool()
    strategy = DirectFixStrategy(pool, "/tmp/repo", verifier=None)
    result = await strategy.execute({"type": "lint_fix", "files_affected": ["--config=/tmp/x"]})
    assert result.success is False
    assert pool.calls == []


@pytest.mark.parametrize(
    "package",
    [
        "--requirement",
        "-r",
        "jinja2 @ git+https://example.invalid/p.git",
        "../../evil",
        "http://example.invalid/pkg.tgz",
        "",
    ],
)
def test_pypi_name_rejects_options_and_urls(package):
    assert _valid_pypi_name(package) is False


def test_pypi_name_accepts_ordinary_distributions():
    assert _valid_pypi_name("jinja2") is True
    assert _valid_pypi_name("langchain-text-splitters") is True


@pytest.mark.asyncio
async def test_dep_bump_refuses_option_shaped_package():
    pool = RecordingPool()
    strategy = DirectFixStrategy(pool, "/tmp/repo", verifier=None)
    result = await strategy.execute(
        {"type": "security_fix", "dep_bump": True, "package": "--requirement"}
    )
    assert result.success is False
    assert "Invalid package name" in (result.error or "")
    assert pool.calls == []


@pytest.mark.asyncio
async def test_dep_bump_installs_validated_name_after_double_dash():
    pool = RecordingPool()
    strategy = DirectFixStrategy(pool, "/tmp/repo", verifier=None)
    result = await strategy.execute({"type": "security_fix", "dep_bump": True, "package": "jinja2"})
    assert result.success is True
    assert pool.calls == [["pip", "install", "--upgrade", "--", "jinja2"]]


def test_glob_expansion_stays_inside_repo(tmp_path):
    repo = tmp_path / "repo"
    outside = tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    (repo / "keep.py").write_text("ok\n")
    (outside / "secret.py").write_text("nope\n")

    files = StoryExecutor._expand_file_globs(
        ["*.py", "../outside/secret.py", "../outside/*.py", "--config=x"],
        str(repo),
    )
    assert files == ["keep.py"]
