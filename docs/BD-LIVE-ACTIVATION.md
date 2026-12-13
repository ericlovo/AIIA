# Live BD activation

The conductor is deployed at revision `bf9d85a`. Its initial synthetic shadow cycle completed all four bots, produced 11 SSE updates during verification, and showed no browser JavaScript errors. These are replay results, not live research or model-quality evidence. Live research remains disabled until an operator explicitly approves its external requests and associated usage.

## What runs where

- **Local Qwen:** installed `qwen3:8b` through loopback Ollama. Extracts bounded public evidence into a schema. A local synthetic-input call was verified; this does not establish extraction accuracy across real sources.
- **Cloud Jev:** existing TypeSafe API, `jev-latest`. One request asks a Choice for research/watch/reject/uncertain, a three-level Score for evidence strength, and a Noul for whether a proposed quote supports its claim. Jev is not running locally on the M4.
- **Discovery:** a fixed Google News RSS query for the configured segment. Each cycle drops already-reviewed headlines from the returned feed, has Qwen pre-screen the eight newest unseen items, and sends only the best gap-clear item to Jev.
- **Output:** durable local research packets awaiting human review. No outreach, CRM writes, account approval, or contact verification writes occur.

The verified pre-activation configuration has airgap enabled, an existing TypeSafe credential configured, and `news.fetch`, `typesafe.signals`, and `web.fetch` disabled. Recheck these conditions before activation; a saved configuration is not proof of current process state.

## Standing daily cadence (shipped off)

The repo roster now defines a standing America/Chicago cadence instead of a
one-off weekend window. Weekdays run 08:00–18:00 every 30 minutes; weekends run
09:00–17:00 hourly. Each open slot rotates one eligible bot (healthcare, PE
technical diligence, alumni/associations, then any client bot that has a BD
contract). SRG stays bound to `synthetic-srg` until an approved tenant binding
exists in config. Inconclusive jobs record a reason and a next-query
suggestion. The snapshot includes a daily summary and a status banner:
`Paused: kill switch on`, `Paused: schedule off`, or `Running`.

`schedule_enabled` defaults to `false`. Studio **Activate daily research**
persists that flag. This change does not flip it on any host.

Live Qwen calls warm `qwen3:8b` with a tiny `keep_alive` ping (same approach as
the Daily Brief) and retry once on `qwen_unavailable`.

## First live activation (operator-owned, still off until you flip it)

Use an operator-owned configuration copied from `local_brain/command_center/config/bd_roster.v1.json`. Keep the repository default roster in replay mode. Use a **separate live database**; do not change a replay database into a live database.

Set these variables in the environment consumed by the service launcher, then restart the service through its existing operating procedure. The paths below are placeholders for operator-selected absolute paths, not literal defaults:

```sh
AIIA_BD_CONFIG=/absolute/operator-config/bd-healthcare-live.v1.json
AIIA_BD_DATABASE=/absolute/operator-state/bd-healthcare-live.sqlite3
AIIA_NEWS_ENABLED=1
AIIA_SIGNALS_ENABLED=1
```

Keep `AIIA_AIRGAP=1`. The existing news and signals flags enable their existing narrow airgap exceptions. Do not alter `AIRGAP_ALLOWED_EGRESS`, disable airgap, install another model, or create another API key for this pilot. Use the already configured `TYPESAFE_API_KEY`; never put its value in the roster or browser.

Apply these changes to the copied roster:

| Field | Standing live value |
| --- | --- |
| `mode` | `"live"` |
| `schedule_enabled` | Leave `false` until you click **Activate daily research** or set this flag |
| `cadence` | Keep the repo weekday/weekend hours; do not add a `schedule_window` |
| `max_attempts` | `3` |
| `max_concurrency` | `1` |
| `job_budget` | Keep repo defaults (`8000` / `6` / `120`) |
| `global_daily_budget` | Keep repo defaults (`200000` / `200` / `7200`) |
| `bot_daily_budget` | Keep repo defaults (`50000` / `50` / `1800`) |
| Segment bots `enabled` | `true` for healthcare, PE, and alumni |
| SRG `enabled` | `true` only if you want it visible; it still will not rotate without a BD contract |
| Healthcare `tenant_id` | An explicit internal research scope, such as `research-healthcare`; this is not a Managed Leads client tenant |
| SRG `tenant_id` | `synthetic-srg` unless a real, approved tenant binding exists |

Retain the existing lease duration and retry-backoff fields. The standing cadence is the schedule; an expired `schedule_window` is ignored when `cadence` is present. After news/signals flags and a live database are in place: release the kill switch, then click **Activate daily research**. There is no general “run one live discovery cycle” HTTP endpoint; `/api/bd/shadow` is replay-only.

The worker begins scheduling when the service starts; an open dashboard is not required. Configuration is read when the service instance starts. Editing the JSON without restarting does not apply new settings.

## Verification and stop control

Read-only checks on the service host:

```sh
curl -fsS http://127.0.0.1:8100/health
curl -fsS http://127.0.0.1:11434/api/tags
curl -fsS http://127.0.0.1:8200/api/signal-jobs
curl -fsS http://127.0.0.1:8200/api/bd/snapshot
```

Confirm airgap remains enabled, the news/signals exceptions are enabled, Qwen is installed, the BD snapshot says `live`, only healthcare is enabled, and the kill switch is off. The signal-jobs status verifies shared retrieval/screening configuration; it does not prove a BD provider call succeeded. Enabling the shared flags can also make previously enabled legacy signal jobs eligible to run; inspect their existing enablement before activation rather than assuming Studio is the only consumer.

Observe the activity stream at `/api/bd/events` and the dashboard. Confirm one real source, local Qwen completion, a real Jev call/verdict, source provenance, measured usage, and a human-review packet. A successful HTTP response or green build alone is insufficient. If all current sources were previously seen, the correct result is `no_new_evidence` with no packet and no model calls. An unreachable provider must remain `data_unavailable`, not be interpreted as an empty market.

The operator stop action is:

```sh
curl -fsS -X POST http://127.0.0.1:8200/api/bd/kill-switch \
  -H 'Content-Type: application/json' -d '{"enabled":true}'
```

Use this only when intentionally stopping the conductor. It cancels active work and prevents further leases; it cannot retract an external request already sent. Resuming uses the same route with `enabled:false` after the cause of the stop is resolved.

## Expanding to a six-hour cadence

After the first live packet is reviewed, an operator can deliberately expand healthcare to a six-hour interval (`21600` seconds): approximately four scheduled windows per UTC day. Restore the roster's daily ceilings: 200,000 tokens / 200 calls / 7,200 seconds globally and 50,000 tokens / 60 calls / 1,800 seconds per bot. Retain the 8,000-token / 6-call / 120-second per-attempt budget and single-worker concurrency.

The ledger reserves **measured estimates with safety floors** (default 2500 tokens / 3 calls / 60 seconds; floors 2000 / 3 / 30) before work starts, including failed and retried attempts. The default per-bot ceiling (50,000 tokens / 60 calls / 1,800 seconds) therefore admits **20 estimated attempts per America/Chicago day**, matching the weekday cadence, instead of ten flat 6-call reservations. The in-job consume ceiling remains the configured `job_budget` (8,000 tokens / 6 calls / 120 seconds). Set `call_reserve_mode` or `seconds_reserve_mode` to `job_cap` to restore those flat daily debits. A per-bot lease burst cap (default one new lease per 1800s while that bot has a queued backlog) prevents a UTC-midnight leftover queue from spending the new day's budget in one burst. Setting `max_attempts:3` permits up to two retries for an individual job but does not guarantee retry capacity for every job. Failures early in the day can consume capacity needed by later windows.

These limits control reservations, request count, and elapsed time; they are **not a dollar spending cap**. Visible payload bytes and output limits provide conservative token preflight estimates. Provider-internal usage cannot be guaranteed before the response; reported usage exceeding its reservation stops downstream processing. Cold inference can also exceed the 120-second attempt wall limit. Do not raise limits merely to hide repeated failures.

## Evidence and enrichment limitations

RSS discovery supplies headlines and publisher links, not complete primary-source documents. The pipeline does not automatically resolve or fetch publisher pages, crawl websites, or search for contacts across the web. Consequently, automated discovery usually yields signals rather than email/telephone enrichment.

Emails and telephone numbers are retained only when present verbatim in the provided source text, with offsets and URL provenance. They are not verified identities or permission to contact. Consumer insights are labeled hypotheses, not demonstrated consumer findings. Source-key dedup does not merge different syndications of the same underlying event.

An operator can supply a longer public primary-source excerpt through `POST /api/bd/sources`, after configuring an exact `source_allowlist` for the segment bot. See [Public-source enrichment](BD-PUBLIC-SOURCES.md) for the strict hash/timestamp/schema contract. Imports are labeled human supplied and not independently fetched; they still invoke cloud Jev in live mode and consume the same budget. They are not an offline route around egress controls. Primary-source auto-fetch and autonomous contact enrichment remain future work.

## Client BD activation is a separate gate

Managed Leads already exposes tenant-bound read APIs; the issue is not a missing generic account API. The implemented adapter supports GET account list/detail, validates the response workspace, uses server-side read credential references, follows no redirects, and never uses browser/admin cookies. Its verified contract and source links are documented in [Public-source enrichment](BD-PUBLIC-SOURCES.md).

A client bot additionally needs:

1. The exact authorized Managed Leads workspace as its `tenant_id`.
2. An explicit `research_segment` from `healthcare`, `pe-technical-diligence`, or `alumni-associations`. Studio does not infer the client's industry from its name.
3. A server-only `managed_leads` block containing the fixed `base_url` `https://managed-leads.vercel.app`, matching `workspace_id`, and existing environment-variable references `client_id_env` and `token_env` for a least-privilege read integration.
4. Verified credential provisioning and a verified workspace-bound read. Credential presence alone does not establish access.
5. A reviewed **narrow egress design**. The adapter currently asks the existing `web.fetch` gate; that gate has no opt-in exception under the current airgap policy. News/signals flags do not enable it. Client reads therefore cannot activate with the current policy unchanged. Do not broadly allow `web.fetch` or disable airgap to work around this; a scoped read policy/code change requires explicit approval.

The Managed Leads detail response exposes contact `hold`, `optedOut`, and `verified`. It does **not** expose a requested-contact-date restriction. The human workspace has a separate `dueDate` workflow field, but Studio must not reinterpret it as that missing contract. Client research currently verifies account-list availability without guessing identity joins between discovered organizations and CRM accounts. Raw CRM data never enters Qwen or Jev public-evidence payloads. No configured read, high fit score, or completed packet lifts the contact hold: outreach remains unavailable pending verified identity, restrictions, requested dates, and human action.

## Export to Managed Leads (shadow only, off by default)

Studio does not write to Managed Leads unless every gate below is on. Unset,
behavior is identical to today: packets stay on the Mini after a human decides
`research_next` on the Desk.

Gates, all required:

1. Service env `AIIA_MANAGED_LEADS_EXPORT_ENABLED=1`. Any other value (including
   unset, `true`, or `TRUE`) leaves export off. This is **not** added to
   `AIRGAP_ALLOWED_EGRESS`. Keep `AIIA_AIRGAP=1`.
2. Conductor kill switch off.
3. Per-bot roster `managed_leads.export` exactly
   `{"enabled": true, "credential_file": "/absolute/path"}`. `enabled` defaults
   to remaining off unless this object is present and true. Live mode and a
   non-synthetic `tenant_id` are required when enabled.
4. Credential file: `0600` in a `0700` directory, outside git, shape
   `{baseUrl, workspaceId, runnerId, token}` with `baseUrl` pinned to
   `https://managed-leads.vercel.app` and `runnerId` starting with
   `aiia-studio-`. Provision the token through the existing private credential
   workflow. The file is never read unless the env flag is set.

Export runs once per worker tick **after** the kill-switch check, at most five
packets. Only packets a human moved to `research_next` are submitted. The
envelope is shadow-only: `identityStatus: unknown`, `decision: pending`,
`contacts: []`, `routingTrail.mode: live`. Emails and phones in the Studio
packet stay on the Mini. Failures record `packet_export_failed` and retry on a
later tick; a changed assignment/ICP returns 409 and the next tick refetches.
Desk and Record show `Sent to Managed Leads (shadow) · receipt …` after a
receipt, or `export failed — will retry`.

Do not set the env flag, roster `enabled`, or credential file in this
repository. Activation is operator-owned and pairs with the Managed Leads
`AGENT_STUDIO_TENANT_IDS` allowlist (separate draft).

## Showing an operator-managed schedule in Studio

The snapshot can describe an operator-managed start/stop window using optional
`schedule_window` configuration. For example, the approved October healthcare
weekend uses:

```json
{
  "schedule_window": {
    "start_at": "2026-10-24T06:00:00Z",
    "end_at": "2026-10-26T05:00:00Z",
    "timezone": "America/Chicago"
  }
}
```

These timestamps describe Saturday 01:00 Central through Monday 00:00 Central.
They are **display metadata**, not an execution timer. The separately installed
operator guard remains responsible for releasing the initial hold, stopping the
conductor at the deadline, disabling the shared news/signals exceptions, and
checking expiry before service startup. Do not configure a window without a
matching operational guard. Configuration changes take effect after restart.

Studio projects the next eligible epoch-aligned window from enabled bot intervals
and already-enqueued jobs. A paused conductor still needs its operator or guard;
the display is not a promise that a job will start. Budget limits, worker health,
and provider availability can also prevent execution. Old successful model
observations are labeled stale/unverified, not presented as a new provider outage.
