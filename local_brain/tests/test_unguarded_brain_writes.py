"""Ratchet: new Brain write routes must take verify_api_key or join this list.

Command Center auth is Cloudflare at the edge (see test_command_center_bind.py
and PR #170). This file only covers the Brain on :8100.
"""

from __future__ import annotations

import ast
from pathlib import Path

BRAIN_ROOT = Path(__file__).resolve().parents[1]
HTTP_WRITE = {"post", "put", "patch", "delete"}

# Write routes that currently ship without Depends(verify_api_key). Adding a
# new Brain write without the key or without updating this set must fail CI.
# Removing a path from this set is the right change when a route gains a key.
UNGUARDED_WRITE_ALLOWLIST = frozenset(
    {
        ("POST", "/v1/aiia/speak"),
        ("POST", "/v1/aiia/speak/stop"),
        ("POST", "/v1/aiia/voice"),
        ("POST", "/v1/aiia/tts"),
        ("POST", "/v1/aiia/pre-commit-check"),
        ("POST", "/v1/aiia/review-commit"),
        ("POST", "/v1/files/index"),
        ("POST", "/v1/journal/ingest"),
        ("POST", "/v1/research/topics"),
        ("POST", "/v1/research/erdos"),
        ("POST", "/v1/research/literature"),
        ("POST", "/v1/research/topics/{topic_id}/run"),
        ("POST", "/v1/voice/transcribe"),
    }
)

MOUNTED_ROUTERS = (
    BRAIN_ROOT / "indexer" / "router.py",
    BRAIN_ROOT / "journal" / "router.py",
    BRAIN_ROOT / "research" / "router.py",
    BRAIN_ROOT / "voice" / "router.py",
)


def _router_prefix(path: Path) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Name) or func.id != "APIRouter":
            continue
        for kw in node.keywords:
            if kw.arg == "prefix" and isinstance(kw.value, ast.Constant):
                return str(kw.value.value)
    return ""


def _write_routes(path: Path, prefix: str = "") -> list[tuple[str, str, bool]]:
    found: list[tuple[str, str, bool]] = []
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                continue
            method = decorator.func.attr
            if method not in HTTP_WRITE or not decorator.args:
                continue
            route_node = decorator.args[0]
            if not isinstance(route_node, ast.Constant) or not isinstance(route_node.value, str):
                continue
            keyed = "verify_api_key" in ast.unparse(decorator)
            found.append((method.upper(), prefix + route_node.value, keyed))
    return found


def test_no_new_unguarded_brain_write_routes():
    routes = _write_routes(BRAIN_ROOT / "local_api.py")
    for router_path in MOUNTED_ROUTERS:
        routes.extend(_write_routes(router_path, _router_prefix(router_path)))

    unguarded = {(method, route) for method, route, keyed in routes if not keyed}
    extra = sorted(unguarded - UNGUARDED_WRITE_ALLOWLIST)
    stale = sorted(UNGUARDED_WRITE_ALLOWLIST - unguarded)
    assert extra == [], (
        "New Brain write route(s) without verify_api_key. Add Depends(verify_api_key) "
        "or, if this must stay open, extend UNGUARDED_WRITE_ALLOWLIST: "
        + ", ".join(f"{m} {p}" for m, p in extra)
    )
    assert stale == [], (
        "Allowlisted Brain write route(s) are now keyed or gone. Remove them from "
        "UNGUARDED_WRITE_ALLOWLIST: " + ", ".join(f"{m} {p}" for m, p in stale)
    )


def test_allowlist_is_nonempty_until_writes_are_keyed():
    # Guard against someone emptying the set and silencing the ratchet.
    assert ("POST", "/v1/journal/ingest") in UNGUARDED_WRITE_ALLOWLIST
    assert ("POST", "/v1/research/topics") in UNGUARDED_WRITE_ALLOWLIST


def test_brain_proxy_auth_still_sees_keyed_memory_route():
    # Cross-check the existing AST helper so the two inventories cannot drift
    # on the memory write that production clients depend on.
    from local_brain.tests.test_brain_proxy_auth import _decorator_paths

    routes = _decorator_paths(ast.parse((BRAIN_ROOT / "local_api.py").read_text()))
    assert routes.get("/v1/aiia/remember") is True
    assert routes.get("/v1/aiia/speak") is False
