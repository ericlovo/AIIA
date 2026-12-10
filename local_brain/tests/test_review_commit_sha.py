"""review-commit must not pass git option flags as a revision."""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from local_brain.local_api import safe_git_rev


@pytest.mark.parametrize(
    "value",
    ["HEAD", "HEAD~1", "HEAD^2", "abc1234", "a" * 40],
)
def test_safe_git_rev_accepts_head_and_hex(value):
    assert safe_git_rev(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "--output=/tmp/pwned",
        "-1",
        "--format=%H",
        "HEAD~1; rm -rf /",
        "HEAD^{/oops}",
        "",
        "origin/main",
        "refs/heads/main",
    ],
)
def test_safe_git_rev_rejects_options_and_junk(value):
    with pytest.raises(HTTPException) as exc:
        safe_git_rev(value)
    assert exc.value.status_code == 400
    assert exc.value.detail == "invalid git revision"
