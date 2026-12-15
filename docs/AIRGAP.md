# Air-Gap Mode

One flag turns the Brain into a local-only runtime: inference, embeddings,
retrieval, and memory all stay on the box, every cloud egress point is denied
except the explicit Voice Conductor allowlist (`xai.realtime`) and three
conditional exceptions that are off unless their own flag is set, and each
denied attempt is reported to Sanction as audit evidence. This is the
enforcement core of **Sanction Local** — the deny-list plus the audit export
*is* the "data never leaves the building" artifact.

## Enabling

```bash
# .env (or the launchd plist environment)
AIIA_AIRGAP=1
```

Effects, applied in `local_brain/config.py`:

- `execution_enabled` is forced **off** (the execution engine spawns the
  `claude` CLI — cloud egress).
- `autonomy.research_enabled` is forced **off** (the literature loop fetches
  arbitrary URLs).
- Every registered egress point (below) is denied by `local_brain/egress.py`,
  except `xai.realtime` (Voice Conductor ephemeral token mint) and, only when
  their flags are set, `slack.capture_ack`, `slack.memory_post`,
  `slack.file_fetch`, `typesafe.routing`, `news.fetch`, `typesafe.signals`, and
  `managed_leads.runner`.

Cloud API keys may remain set; they are inert except `XAI_API_KEY`, which
Voice Conductor may use to mint a short-lived xAI token. `aiia doctor`
reports other keys as "configured but inert under AIIA_AIRGAP".

## The egress kill list

| Tool name | Call site | Deny behavior |
|---|---|---|
| `anthropic.messages` / `openai.messages` / `groq.messages` | journal distiller | distillation skipped, raw transcript preserved |
| `groq.whisper` | journal transcription | `TranscriptionError` (local faster-whisper voice path unaffected) |
| `slack.post` | none; the old `POST /v1/aiia/slack` route was removed because it imported a module that was never committed | always denied, even when either Slack exception below is enabled; stays registered so any future call site is denied |
| `slack.capture_ack` | Slack receipt worker (fixed save and promotion receipts, no captured text) | **conditional airgap exception** — allowed only with `AIIA_SLACK_ACK_ENABLED=1`; otherwise denied and receipts stay queued |
| `slack.memory_post` | Slack memory post worker (human-approved memory text to one allowlisted channel, and the daily digest) | **conditional airgap exception** — allowed only with `AIIA_SLACK_MEMORY_POST_ENABLED=1`; otherwise denied and posts stay queued |
| `slack.file_fetch` | Slack file worker (downloads a file a person attached to a capture mention; inbound bytes, nothing but the bot token sent) | **conditional airgap exception** — allowed only with `AIIA_SLACK_FILE_CAPTURE_ENABLED=1`; otherwise denied and files stay pending |
| `news.fetch` / `typesafe.signals` | public signal jobs (see `PUBLIC-SIGNAL-JOBS.md`) | **conditional airgap exceptions** — `AIIA_NEWS_ENABLED=1` and `AIIA_SIGNALS_ENABLED=1` |
| `managed_leads.runner` | BD Desk export of human-approved packets to the Managed Leads shadow ledger | **conditional airgap exception** — allowed only with `AIIA_MANAGED_LEADS_EXPORT_ENABLED=1` **and** host `managed-leads.vercel.app`. Off by default. Never added to `AIRGAP_ALLOWED_EGRESS`. Shadow only: unconfirmed identity, pending decision, no contacts. |
| `google.tts` | speak endpoints | client never initialized; macOS `say` fallback |
| `anthropic.claude_code` | execution engine / story runner | engine refuses to start; runner exits at arg-parse |
| `web.fetch` | research literature loop | force-disabled + fetch guard |
| `xai.realtime` | Voice Conductor ephemeral token | **airgap exception** — status can be `connected` if a key is present; `POST /api/voice/session` may mint |
| `typesafe.routing` | advisory agent-routing suggestion for the New assignment form | **conditional airgap exception** — allowed only with `AIIA_TYPESAFE_ENABLED`; a human must also consent per request, and a denial returns 503 with no call made |

**Permitted egress:** the Sanction control plane (`SANCTION_API_URL`) —
governance metadata (tool names, token counts, decisions), never content —
plus the Voice Conductor exception (`xai.realtime`) so Studio/PWA can hold
the mic while the Mini mints an xAI ephemeral token. Do not add other tools
to `AIRGAP_ALLOWED_EGRESS`.

The routing advisor sends a human-written brief plus candidate agent names and
skills. Agent IDs never leave: candidates are aliased locally. It is advisory —
it creates no assignment, runs nothing, and no scheduled loop calls it.

The two Slack exceptions and the routing advisor are conditional, not static. `airgap_allows_tool()`
allows `slack.capture_ack` only while `AIIA_SLACK_ACK_ENABLED=1` and
`slack.memory_post` only while `AIIA_SLACK_MEMORY_POST_ENABLED=1`, each read at
decision time. Do not add either to the `AIRGAP_ALLOWED_EGRESS` frozenset:
that would allow them with the flag off. Enabling one never enables the other
or `slack.post`. `slack.capture_ack` sends only fixed receipt text. The
`slack.memory_post` exception does transmit captured text, but only text a
person explicitly marked for Slack when logging it, only to the single channel
in `AIIA_SLACK_MEMORY_POST_CHANNEL_ID`, and only back to the workspace it was
captured from (see `docs/SLACK-PERFORMANCE-LABS.md`). An install that must keep
all captured text on the box leaves `AIIA_SLACK_MEMORY_POST_ENABLED` unset. For a fully offline install that must also
block voice, remove `xai.realtime` from that allowlist (or unset the xAI
key). Point `SANCTION_API_URL` at a local Sanction instance; the client is
config-driven, so this is an env swap, not a code change.

## Decision semantics (fail closed)

`local_brain/egress.py::authorize_egress()`:

- **Air-gap on** → deny, decided locally, unless the tool is in
  `AIRGAP_ALLOWED_EGRESS` (`xai.realtime` only) or is a conditional exception whose
  flag is set (`slack.capture_ack`, `slack.memory_post`, `news.fetch`,
  `typesafe.signals`, `managed_leads.runner`, and the other flag-gated points
  in the table). Denied attempts are still
  POSTed to Sanction `/authorize/tool` so the denial persists in the audit
  trail. A failed audit post never converts a deny into an allow. The
  Voice Conductor and Slack exceptions are local allows; they do not unset
  `AIIA_AIRGAP` and do not open any other egress point.
- **Air-gap off, Sanction configured** → ask Sanction synchronously; timeout,
  transport error, or any non-`authorized: true` response ⇒ deny.
- **Air-gap off, Sanction unconfigured** → allow (vanilla OSS behavior;
  governance must never break core AIIA).

The Sanction-side policy that mirrors this posture: a non-empty
`allowed_tools` list (e.g. `["local.ollama", "local.chroma",
"sanction.control_plane"]`) — deny-by-default for every other tool name.

## Verifying nothing leaves the box

```bash
# 1. Status surfaces
curl -s localhost:8100/health | jq .airgap
aiia status          # shows AIRGAP=on + the disabled egress list
aiia doctor          # cloud keys reported as inert

# 2. Probe script — egress states (slack.post disabled) + recent audit rows
bash scripts/airgap_probe.sh

# 3. Unit suite
pytest local_brain/tests/test_airgap.py

# 4. Live network watch during a dogfood session
PID=$(pgrep -f local_brain.local_api)
while sleep 10; do
  lsof -i -P -a -p "$PID" -sTCP:ESTABLISHED | grep -v -e 127.0.0.1 -e localhost
done
# Expect ONLY the Sanction control-plane host — plus api.x.ai if Voice
# Conductor minted an ephemeral token (xai.realtime airgap exception), and
# slack.com only if AIIA_SLACK_ACK_ENABLED or AIIA_SLACK_MEMORY_POST_ENABLED is set.

sudo tcpdump -i any -n 'host api.anthropic.com or host api.groq.com or host api.openai.com or host generativelanguage.googleapis.com'
# Expect silence.
```

## Pulling the evidence artifact

Denied tool authorizations persist as `AuthorizationRequest` rows in Sanction
(kind `tool`, status `denied`, with the policy revision and the exact decision
context — replayable). Export:

```bash
curl -s "$SANCTION_API_URL/audit-events?type=authorization&format=csv" \
  -H "x-api-key: $SANCTION_API_KEY" > airgap-evidence.csv
```

That CSV — every egress attempt, every denial, the policy it ran under — is
the assessor-facing proof.
