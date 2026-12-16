"""Synthetic, offline coverage of the optional Slack lead block."""

import json
import re
from urllib.parse import parse_qs, urlsplit

import pytest

from local_brain.command_center import daily_digest as digest


def item(record="a1", day="2026-12-04", **fields):
    return {
        "accountId": record,
        "name": f"Organization {record}",
        "date": day,
        "signal": "The council approved an expansion.",
        "source": "https://public.example.org/announcement",
        **fields,
    }


def board(workspace, *rows):
    return {"workspaceId": workspace, "name": f"Workspace {workspace}", "items": list(rows)}


def render(**kwargs):
    return digest.format_slack_digest(
        date="2026-12-05",
        agents=[],
        assignments=[],
        loops={},
        inbox_counts={},
        products=[],
        customers=[],
        tasks=kwargs.pop("tasks", []),
        **kwargs,
    )


def test_optional_block_keeps_previous_output_and_precedes_tasks():
    assert render() == render(lead_lines=[]) == render(lead_lines=[" "])
    assert "*Leads to review*" not in render()
    line = digest.lead_lines([board("sample", item())])[0]
    body = render(lead_lines=[line], tasks=[{"name": "Synthetic check", "last_status": "failed"}])
    assert body.startswith("*AIIA · ")
    assert body.index("*Leads to review*") < body.index(line) < body.index("*Blocked*")
    assert "Workspace sample" in line and "Organization a1" in line
    assert "The council approved an expansion." in line and "2026-12-04" in line
    assert "<https://public.example.org/announcement|Source>" in line


def test_round_robin_uses_most_recent_distinct_record_per_workspace():
    rows = digest.lead_lines(
        [
            board("one", item("older", "2026-12-02"), item("new"), item("new")),
            board("two", item("undated", ""), item("second", "2026-12-03")),
        ]
    )
    assert len(rows) == 3
    assert "Organization new" in rows[0] and "Organization second" in rows[1]
    assert "Organization older" in rows[2]
    assert "Undated" in digest.lead_lines([board("one", item(day="invalid"))])[0]


@pytest.mark.parametrize("delivery", ["", "batch/&+"])
def test_link_binds_both_workspace_and_record_to_the_board(delivery):
    tenant = "synthetic/+& #1"
    record = "row/# ?&"
    row = item(
        record if not delivery else "",
        name="Synthetic organization",
        deliveryId=delivery,
        candidateId=record if delivery else "",
    )
    line = digest.lead_lines([board(tenant, row)])[0]
    target = urlsplit(re.search(r"<(https://managed-leads[^|]+)\|Review>", line)[1])
    assert target.netloc == "managed-leads.vercel.app" and target.path == "/"
    assert parse_qs(target.query) == {"workspace": [tenant]}
    assert json.loads(parse_qs(target.fragment)["lead"][0]) == [tenant, delivery, record]


@pytest.mark.parametrize(
    "source",
    [
        "",
        "http://public.example.org",
        "https://127.0.0.1/private",
        "https://[::1]/private",
        "https://example.internal/private",
        "https://user:password@public.example.org",
        "https://public.example.org/x|Click>\n<!channel>",
        "https://public.example.org/%0D%0A",
        "https://public.example.org/?email=contact%40example.org",
        "https://public.example.org/?token=secret",
    ],
)
def test_unsafe_source_is_skipped_without_displacing_good_evidence(source):
    rows = digest.lead_lines([board("one", item("unsafe", source=source), item())])
    assert len(rows) == 1 and "Organization a1" in rows[0]


def test_text_cannot_add_mentions_links_or_contact_details():
    row = item(
        name="*Example* & <@U123>",
        signal=(
            "Approved\n<!channel> @here ~expand~ \x60now\x60 <https://bad.example|link>"
            " https://bad.example user@example.org +1 (800) 555-0100"
        ),
        contact="Ignored contact field",
    )
    line = digest.lead_lines([board("one", row)])[0]
    assert "Example &amp;" in line and "Approved" in line
    assert line.count("<") == line.count(">") == 2 and line.count("*") == 2
    for forbidden in ("\n", "@", "channel", "bad.example", "555", "Ignored", "~", "\x60"):
        assert forbidden not in line


def test_long_rows_and_overflow_keep_complete_links_and_headers():
    rows = digest.lead_lines(
        [board(str(i), item(name="Synthetic " * 20, signal="Evidence " * 100)) for i in range(5)]
    )
    assert len(rows) == 3 and len("\n".join(rows)) < 1400
    assert all(row.endswith("|Review>") and "|Source>" in row for row in rows)
    body = render(lead_lines=[*rows, "fourth"])
    assert "fourth" not in body and "1 more leads to review" in body
    body = render(
        lead_lines=["x" * 3000, *rows],
        tasks=[{"name": "Check " + str(i), "last_status": "failed"} for i in range(30)],
    )
    assert len(body) <= 3000 and "x" * 50 not in body
    assert body.count("|Review>") == 3 and "*Blocked*" in body
    assert "more blocked" in body


def test_long_review_link_keeps_the_buying_signal_and_avoids_a_partial_following_sentence():
    first = "The agency is replacing its records system across three regional field offices."
    row = item(
        "r" * 130,
        name="Example Agency / " + "Regional assignment team " * 3,
        signal=first + " Eligibility terms are in the attachment.",
    )
    lines = digest.lead_lines([board("a" * 21, row)])
    assert len(lines) == 1 and "Example Agency — " + first in lines[0]
    assert "Eligibility" not in lines[0] and "…" not in lines[0]
