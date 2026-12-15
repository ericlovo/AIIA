# ⌬ AIIA — Changelog

All notable changes to AIIA are documented here. This project adheres to
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **BD suppression matching strips generic org-type words.** Candidate and
  suppressed organization names drop leading/trailing tokens such as
  government, department, board, and legal suffixes, and treat `County of
  Example` as `Example County`, so civic and corporate variants match the
  same core name. A one-token core still matches only an identical core
  (`Northwind` does not match `Northwind Foods`). See
  [docs/BD-ICP.md](docs/BD-ICP.md).

- **BD conductor yield without extra Jev spend.** Qwen pre-screens up to eight
  unseen RSS items in a job, ranks gap-clear evidence, and sends only the best
  item to Jev (still one Jev call per job). Budget days use America/Chicago
  (configurable) instead of UTC, and a per-bot lease burst cap spreads a
  midnight backlog. Daily token reservations default to a measured estimate
  with a 2000-token floor instead of the flat 8000-token job cap. Withholds
  persist organization, headline, URL, quote, and Jev scores on the snapshot.
  Kill switch, review gates, and withhold thresholds are unchanged.

- **BD measured call and seconds reserves.** Daily call and seconds
  reservations now default to a measured estimate (3 calls, 60s, with safety
  floors) instead of the full 6-call / 120s job caps, so 20 weekday cadence
  jobs fit the default per-bot limits (60 calls, 1800s, 50,000 tokens).
  `call_reserve_mode` / `seconds_reserve_mode` of `job_cap` restore the old
  flat debit. Per-job in-run ceilings stay `job_budget`. Snapshot
  `budget_policy` describes the measured reserves. Kill switch, review gates,
  and withhold thresholds are unchanged.

### Fixed

- **Studio stalls while Research is open.** The BD snapshot loads every job
  under the SQLite write lock. It ran on the Command Center event loop once a
  second for every open tab and again on each card click, so one slow read
  held up every Studio request. Snapshots and packet-review saves now run in a
  worker thread, and all live-stream subscribers share one snapshot per second.
  The kill switch stays on the loop because it cancels an asyncio task.

- **BD conductor discovery starved and over-constrained its own search.** The
  seen-evidence filter now runs before the eight-item screen cap, so reviewed
  headlines no longer hide older unseen ones behind `no_new_evidence`. With a
  private ICP, the query rotates `geography`, `geography+buyers` and
  `geography+sectors` per completed job instead of requiring every group at
  once, and long term lists drop whole terms instead of being cut mid-group
  (which produced an unbalanced query and silently lost geography). The
  `public_sources` step event records the variant label. Still one Jev call per
  job; budgets, thresholds, egress gates and review gates are unchanged.
- **Studio morning-note latency.** `GET /api/studio/morning-note` now serves the
  last stored payload from a 5-minute in-process TTL cache with
  stale-while-revalidate, so Command Center clients are not blocked on
  `collect_digest`. Per-source digest collectors time out independently and
  report `data_unavailable` instead of stalling the whole home request. The
  response shape is unchanged except for a `generated_at` timestamp.

### Added

- **Private BD ICP and suppression lists.** Segment bots (starting with
  `healthcare`) can load a per-customer ICP profile and do-not-prospect list
  from `~/.aiia-private/bd-icp` (or `AIIA_BD_ICP_DIR` / roster `icp_dir`).
  Missing files leave behavior unchanged. Matching organizations are withheld
  as `suppressed_existing_customer_pipeline` before Jev. Discovery queries and
  Qwen/Jev prompts take a compact ICP summary. `/api/bd/snapshot` reports
  `icp_loaded`, the customer label, `suppression_count`, and today's
  suppressed-withhold count — never suppression names. Product
  `typical_ratio_of_sits` may be a number or a 1–2 number range in `[0, 1]`.
  Fail-closed logs name the failing top-level key, not values. See
  [docs/BD-ICP.md](docs/BD-ICP.md).

- **Standing BD research cadence.** The conductor now has a versioned
  America/Chicago weekday/weekend schedule, per-slot bot rotation, Qwen
  `keep_alive` warmup with one retry, inconclusive next-query suggestions, and
  a daily summary. Studio shows an explicit `Paused: kill switch on` /
  `Paused: schedule off` / `Running` banner and an **Activate daily research**
  control. The default roster stays off.

- **Synthetic research shadow preparation.** Added an opt-in, replay-only backend
  with tenant-scoped leases, bounded jobs, review receipts and mocked staging.
  Added Managed Leads v1 contract alignment and a separate explicit private-file
  shadow submission utility. Production services and schedules remain unchanged.

- **Action-first Slack daily digest.** Separate actionable PRs from draft and
  dependency background, summarize stale stories as backlog, distinguish merges
  from deployments, and keep failures concise with details in Studio.

- **Mindmoor feature delivery in Projects.** Roadmap features link explicitly to
  assignments and PRs, with execution/review state, agent navigation, PR-head
  GitHub Actions evidence and source timestamps. Link edits reject stale versions
  and persist atomically. Last reported GitHub deployments show environment,
  revision and provider state separately; a merge or green workflow never proves
  that a feature is live. Partial reads and missing links remain visible.

- **Bot context and task shortcuts.** Bot cards show last activity and a one-line
  outcome. Bot details include expandable, paginated run history and three
  configuration-backed use cases, with optional additional context and free-form
  task submission. Existing bot descriptions supply defaults without changing
  model or execution settings.

- **Studio morning note.** The default landing view is a one-screen note
  (greeting, where things stand, needs you, ask for anything) fed from the
  same digest/product-line data. Existing Studio views stay behind Details.
  Approve / Not now use the existing inbox promote/dismiss and assignment
  review/dismiss endpoints. Ask creates an assignment and picks the agent
  from roster `kind` / `use_when` / `handles`. The page never says runs,
  loops, inbox, or sources.
- **Bots in Studio.** Open a named bot, read its latest output and give it a
  task. Work and Projects stay in primary navigation; detailed views remain
  under More with existing deep links. Added optional local chat timing
  metrics and an inventory-first, opt-in synthetic model benchmark.
  See [the evaluation notes](docs/STUDIO-BOTS-AND-LOCAL-MODELS.md).
- **Slack captures keep their attached files.** People mention the bot with a
  document and no words, so the event text was only the mention and, after
  #100, the capture was dropped. A mention with files is now a capture: the
  inbox row says what was attached, and a new file worker (opt-in with
  `AIIA_SLACK_FILE_CAPTURE_ENABLED=1`, egress point `slack.file_fetch`)
  downloads each file with the bot token, saves it under
  `command_center/capture_files/<capture>/`, reads text and PDF content, and
  appends an excerpt to the capture so it reads in the inbox and can be logged
  to memory. Logging to memory also indexes the full file text in the knowledge
  store. Failed fetches say why (`missing_scope`, `file_too_large`) and can be
  retried; `POST /api/memory-inbox/{id}/files` attaches a file by id to an
  older capture.
- **Logging to memory posts to Slack by default.** The promote request's
  `post_to_slack` now defaults to "when the Mini can": the approved text goes to
  the allowlisted channel with a provenance line (who captured it, which loop
  proposed it, which files) unless the caller opts out. Loop proposals, which
  have no workspace, may be posted; another workspace's text still may not.
- **Daily Digest built-in task.** One status line per product (`shipped` /
  `blocked` / `waiting on you`) from the checked-in product map
  (`config/digest_products.json`, override `AIIA_DIGEST_PRODUCTS`), then a
  **Customers** block in the same form (TRS / Alumni Nations / Smart
  Medical; unmapped customers say `not mapped yet`), then at most five
  **Needs a decision** inbox items (Slack or product-tagged; the rest
  collapse by source), then a compressed agent/loop/built-in footer on
  the inbox row. The Slack post is a separate morning-note: one status
  emoji per line, empty segments omitted, bold only names and
  `waiting on you`, no activity counts unless something failed, and
  `_Details in Studio_`. Collectors still read mounted repos for merged PRs, failing CI
  on `main`, conflicts, ready drafts, and Mindmoor `production`/`alumni`
  behind `main` via `git rev-list --count`. Unmounted products say so on
  that line. Studio agents map via suite, memory namespace, repo, or
  optional handles/kind. No model, no `git fetch`, no new egress. Filed
  once per day as an inbox row with source `digest` and, when memory posts
  are configured, posted once to the channel through the same outbox.
  GitHub remotes with HTTPS userinfo still resolve to `owner/repo` only
  (the shared `_origin_slug` helper now parses those remotes the same
  way); tokens never enter the lines. See
  [docs/HANDOFF-DAILY-DIGEST.md](docs/HANDOFF-DAILY-DIGEST.md).
- **Built-in cron tasks keep a wall clock.** A task may declare `schedule_tz`;
  Daily Brief and Daily Digest run at 07:00 and 07:40 America/Chicago instead
  of UTC minutes. A cron task is due once today's local slot has opened and it
  has not already run on that local date, so a busy minute no longer skips a
  day and a morning restart cannot run the same job twice. Jobs shows the zone.

### Changed

- **Command Center `repo_sync` is fetch-only by default.** The Mini production
  checkout (`~/aiia-brain/AIIA-public`) is no longer fast-forwarded every 6
  hours. The task fetches origin, reports how far HEAD is behind `origin/main`,
  and re-indexes files at HEAD. Set `AIIA_REPO_SYNC_PULL=1` to opt into
  `git pull --ff-only origin main`; that path refuses a dirty tracked tree or a
  non-fast-forward, then GETs Brain `/health` on :8100. A failed verify fails
  the run and does not restart Brain. The summary reports this run's HEAD
  movement (not a stale stored index SHA). Official path:
  [docs/MINI-UPDATE.md](docs/MINI-UPDATE.md).

### Security

- **Command Center verifies the Cloudflare Access login itself.** Every HTTP
  request and WebSocket handshake that is not a direct loopback call must
  carry a valid `Cf-Access-Jwt-Assertion` token: RS256 signature checked
  against the team's cached JWKS, plus `aud`, `iss` and `exp`. A deleted or
  misconfigured Access policy now fails closed instead of exposing the
  approve endpoints. Only the two HMAC-verified Slack paths are exempt.
  Direct loopback callers (CLI, MCP server, scheduled scripts) need no token;
  tunnel traffic is told apart from them by its forwarding headers and public
  `Host`, which also blocks DNS rebinding. Refusals are a 401 with
  `{"detail": "authentication_required", "reason": ...}`, and Studio shows
  "session expired" only on that evidence; a failed fetch keeps the generic
  connection message. Adds the `PyJWT[crypto]` dependency.
  **Deploy:** set `CF_ACCESS_TEAM_DOMAIN` and `CF_ACCESS_AUD` on the Mini
  before restarting, or every request through the tunnel gets 401. With both
  unset, only direct loopback works, and the server logs that loudly. Docker:
  the container sees the bridge address, not loopback, so `docker compose`
  needs both variables set and a token on every request.

- **Command Center listens on loopback by default.** It has no auth of its
  own; remote access goes through the Cloudflare tunnel, which authenticates
  at the edge. It bound `0.0.0.0:8200`, so the Mini's LAN could skip that
  login and reach the approve endpoints. It now binds `127.0.0.1`
  (`COMMAND_CENTER_HOST` overrides), and Docker publishes 8200 on the host's
  loopback only.

### Fixed

- **Daily Brief skips opt-in monitors and survives local-model failures.** App
  Analyst and AIIA Platform report `not_configured` when unset (PR #150); the
  07:00 CT brief no longer treats them as offline or asks Eric to recover them.
  Only configured offline/degraded services are listed as failures.
  `POST /v1/aiia/ask` retries one ollama/qwen failure with backoff and returns
  a structured 4xx/503 instead of an unhandled 500. When generation is still
  unavailable, the brief writes a partial evidence-only note for that section.

- **Studio attention versions the whole identical-evidence group.** Acknowledging
  or restoring one completed report now bumps `review_version` on every current
  sibling with the same evidence. A stale sibling can no longer re-acknowledge
  after a restore and hide the group again. Output review verdicts are unchanged.

- Bound Daily Brief generation and forward output limits to the local model; surface
  explicit timeout failures. Scheduled test failures now retain their report and
  mark the task failed, with required asyncio plugin checks and an optional test
  interpreter. Studio and the digest recognize explicit production verification
  receipts separately from unverified merges.

- Daily Brief warms the local model, uses an 8k context window, and retries once
  on a generation timeout so a cold qwen3:8b load at 07:00 is not a 504. HTTP 504
  names the model and Ollama deadline. The scheduled test runner isolates Mini
  launchd env and `~/.aiia` so host flags cannot fail default-off assertions.

- **Scheduled Test Runner hermeticity for TypeSafe + Sanction.** Isolating
  `AIIA_AIRGAP` without isolating `SANCTION_API_URL` / `SANCTION_API_KEY`
  unmasked hybrid fail-closed on the Mini, so thirteen TypeSafe advisor
  tests failed only on that host. The suite now scrubs Sanction credentials
  too, scopes the TypeSafe httpx mock to the advisor module, and re-runs
  those modules under a Mini-like launchd environment so a future leak
  fails on CI.

- **Digest product lines stay green unless a live PR is actually blocked.**
  Draft PRs and skipped Codex drafts no longer count as conflict or check
  blockers (no more `#117 conflict` plus `skipped: 1 codex drafts (#117)`).
  Superseded PRs also stay off the red line. Only non-draft open PRs with
  failing checks or merge conflicts turn a product red. `Stale story:`
  inbox rows become one backlog count instead of dozens of Needs-you
  decisions. Daily Brief now forwards `think: false` through `/v1/aiia/ask`
  so qwen3 does not spend the token budget on hidden reasoning.

- **Public repository hygiene.** Generalized operator and deployment details in
  documentation, replaced a private endpoint example, and stopped tracking monitor
  snapshots. Existing installations must preserve their local snapshot before
  updating across this removal. Runtime paths and behavior are unchanged.

- **Studio dashboard builds on case-insensitive filesystems.** `morningNote.ts`
  sat next to `MorningNote.tsx`, so TypeScript on macOS treated them as one
  module (`TS1261` / `TS2724`). The model now lives in `morningNoteModel.ts`,
  and CI fails if tracked paths or TS/JS module stems collide ignoring case.
- **Slack daily digest names real work.** Held PRs stay off blocked/waiting
  (config hold list plus a `hold` label). Merge asks are only ready,
  non-draft PRs Eric owns (configured login, not `codex/*`); Sanction and Codex
  drafts never create an ask. Dependabot and Codex drafts are summarized as
  `skipped`. Unmounted MIA/Morrow read GitHub by configured slug. Inbox
  `Needs you` dedupes and drops stale next-best/confirm-shipped rows.
  Daily Brief failures include the short error. Smart Medical is a
  consulting customer with no repo.
- **Bot context preparation keeps Studio responsive.** Repository and GitHub
  context collection runs off the event loop while preserving the run lock.
- **Cron catch-up is once per local day.** A restart before 07:40 Chicago used
  to run Daily Digest and Daily Brief immediately (`last_run` empty) and again
  at the wall-clock time. Catch-up now waits for today's slot in `schedule_tz`
  and will not fire a second time on the same local date, including the morning
  Daily Brief moved from 08:00 UTC to 07:00 Chicago.
- **Captures with several attachments keep every excerpt.** Finishing a file
  fetch used to mark it `done` even when the idea was already near the 8k cap,
  so the later files of a 2–3 attachment mention never appeared in the inbox
  row. Every file now gets a fair share of the remaining budget (with an
  explicit `[truncated]` note) and is marked done only after that text is
  stored.
- **Log to memory on a digest row is idempotent.** The digest already queues a
  Slack post keyed by idea, so promoting it hit the unique constraint, returned
  503 after the Brain fact existed, and retries created orphan facts. Promote
  now skips an existing post, reserves the idea before the Brain write, and a
  retry returns the existing `memory_id` without a second fact.

- **Scheduled loops classify on evidence, not on what the model wrote.** A
  failed or incomplete read can produce reassuring output, so model prose never
  clears anything:
  - *Verified no change* (every read succeeded and matched the last run's
    inputs): recorded in a new `loop_checks` history, with no attention item,
    no model run and no review verdict.
  - *Changed inputs*: one reviewable item per observed state, deduplicated by
    fingerprint across windows and restarts.
  - *Incomplete check* (any git or GitHub read failed): no model runs, queued
    work is held, and one deduplicated failure item surfaces until a person
    dismisses it. It is never treated as an all-clear.
  GitHub reads and Local memory now join the fingerprint (both live loops use
  GitHub read, Local memory and Repository read, so they could never skip
  before), and a failed memory fetch makes the check incomplete instead of
  handing the model a placeholder. `GET /api/studio/loop-checks` lists the
  history.
- **A failed git read no longer reads as "clean".** The repository snapshot
  turned any git command that exited with an error into `clean`, so a model
  could report an all-clear for a check that never ran. Failed reads now show
  `unavailable (read failed)` and mark the check incomplete.
- **Unreviewed work is never evicted.** At 250 assignments the registry deleted
  the oldest finished item, including output still awaiting review and
  unacknowledged failures. Only reviewed or dismissed items are evicted now; a
  full registry raises instead, and the scheduler reports it.
- **Read-only loop audit.** `python -m local_brain.scripts.loop_review_audit`
  reports whether the backpressure guard is in the checked-out code and where
  unreviewed scheduled items come from, without changing any record.
- **Studio: one bad record no longer takes the whole Studio down.** Each view
  has its own error boundary with the tabs outside it, so a crash in one view
  leaves navigation working. Partial API payloads that crashed Overview, Today
  and assignment history now render as empty or unavailable.
- **Studio: Today and Overview report the same "Needs attention" count.** Both
  use one definition: output to review, failed runs, and pending git approvals.
  Overview no longer counts an agent's stale `last_error`, which never cleared.
  Overview's "Runs today" now uses UTC, matching Today.
- **Studio: Space activates focused buttons and tabs again** when voice is
  configured. Push-to-talk applies only when focus is not on a control, and
  releasing Space mid-connect ends the hold.
- **Studio: the Agents view shows live Mini status and the real default model**
  instead of a hardcoded "Mini online" and `qwen3:8b`.

### Changed

- **New repository job recipes request concise, evidence-only briefs.** Reports
  use Evidence, Findings and one Next action, with a 220-word instruction and a
  900-token generation cap. Unknown CI/deployment and failed reads must stay
  explicit; tracked file inventories are not evidence of changes. Existing
  agents and schedules are not rewritten, and output still needs human review.

- **Studio: every view has an address.** The Studio uses hash routes
  (`#/today`, `#/assignments/<id>`, `#/agents/<id>`, `#/memory`, `#/map`, ...),
  so views and records can be linked, reloaded, and reached with back and
  forward. Navigation renders once, in a fixed place, and every view uses the
  same page header.

### Removed

- Unreachable Studio components `Direct`, `Mind` and `Files` (no importers).

### Added

- **Agent Studio roster: kind, use-when, and retired.** Agents can carry optional
  `kind` (`coding` | `product` | `ops`), `use_when`, `retired`, and `handles`
  through the existing create/update endpoints. Absent fields stay absent on
  disk: GET derives `kind` from repo/coding tools when unset, falls `use_when`
  back to the one-liner, and treats missing `retired` as false. The Agents view
  groups by kind, shows use-when, product/repo, a Read-only vs Proposes git
  (approval) badge, and `Paused: N awaiting review` when the loop is waiting
  on review. Retired agents are hidden behind Show retired. Assignment,
  handoff, memory-capture, and research pickers use kind optgroups, put
  use-when on the option, and omit retired agents. Channel chips read
  **Studio work** / **Memory inbox** / Slack so work review is not confused
  with the memory inbox. After this lands, set `kind` / `use_when` / `handles`
  on the live Mini agents; this change does not rewrite runtime JSON.

- **Opt-in local recipe evaluation.** Four synthetic cases cover runtime noise,
  uncommitted source changes, untrusted README instructions, failed Git reads,
  and unverified deployment claims. The runner uses the actual job definitions
  and shared Studio prompt builders, creates no Studio records, and saves
  reports and measured usage locally. Format checks are not a truth verdict.
  See [the quality rubric and commands](docs/STUDIO-REPOSITORY-JOB-QUALITY.md).

- **Bulk dismiss on Today.** "Select to dismiss" on Needs attention turns rows
  into checkboxes with Select all (narrowed by the agent filter), a required
  reason and a "Dismiss N items" button. `POST /api/assignments/dismiss` is all
  or nothing: each item carries the review version the person saw, and a
  missing, unsettled, already-dismissed or changed item refuses the whole batch
  and is named in the error. The Studio then refetches and unticks that item so
  it is only resubmitted after a person re-checks it. Dismissal never records a
  verdict: existing verdicts are kept and nothing becomes accepted. Capped at
  250 items per batch.

- **Every Studio agent has a one-liner and one output channel.** `one_liner`
  (max 120) is the job in a sentence; agents that omit it show the first
  sentence of `mission` at read time and are not rewritten. `output_channel`
  is exactly one of `studio_inbox` or `slack` (default inbox). Slack is only
  a declared destination: nothing posts agent output to Slack yet, so every
  successful run is delivered to the Studio inbox and a Slack-declared agent
  shows why (`slack not configured`, or `slack declared; posting not
  implemented`). No Slack scopes or AIRGAP exceptions are added. Completed
  runs record `delivered_channel` and the Work item they opened on the
  ledger; failed or empty runs are recorded as not delivered and open no
  Work item. Inbox delivery reuses the Work review queue from #100 and the
  run's Work item is created before the run is saved, so the ledger row
  links to it. Agents, Switchboard, and the inspector show
  the one-liner, a channel chip, and 14-day value (runs, last run, reviewed
  vs waiting) so agents with zero reviewed output are obvious. A read-only
  helper, `python -m local_brain.scripts.propose_agent_one_liners --file`,
  prints a proposed one-liner diff and never writes live data.

## [0.7.0] — 2026-09-24

Fifteen commits since 0.6.0, seven of them feature work and eight dependency
updates, on one theme: **work now reaches a human queue on its own, and nothing
runs without a person.**

Before this release a finding lived in a report file that its next run
overwrote. Now every source of work lands in one inbox a person reviews: a Slack
capture, a scheduled loop's own output, and proposals filed by the backlog
steward, code review and standup. Each is classified with a rationale that
persists, and the Switchboard reports how a loop's findings actually resolved,
so a loop that produces noise is visible as noise.

The execution boundary did not move. Accepting a finding creates a **queued**
assignment through the existing locked path; a person still starts it. Nothing
in this release runs inference on its own that did not already.

One new egress point, off by default: an advisory routing suggestion that helps
pick an agent. It is registered, governed, denied under air-gap unless switched
on, and requires per-request consent on top of that.

Per-feature entries follow.

### Added
- **Advisory agent routing (opt-in, off by default).** The New assignment form
  can ask an external model which of the candidate agents best fits a brief you
  write, returning a suggestion, a confidence and the tokens it cost. It is
  advice: it creates no assignment, runs nothing, grants no permission, and no
  scheduled loop calls it. `typesafe.routing` is a registered egress point that
  asks `authorize_egress()` before dialing, denied under air-gap unless
  `AIIA_TYPESAFE_ENABLED` is set, and per-request human consent is required on
  top of that. Agent IDs never leave the Mini; candidates are aliased locally.
- **Review health on the Switchboard.** A bounded UTC window of local proposals,
  grouped by source, project and recorded outcome: how many are open, how many
  became work, and the already-fixed, declined and external/tooling rates. Rates
  are shares of reviewed proposals, so an untouched backlog cannot flatter a
  loop. Rows closed before outcomes existed are reported as `Unclassified`
  rather than counted as declined. Every metric opens the existing review inbox
  filtered to itself, and the view reads the stored outcome column; it never
  parses proposal text and starts nothing.
- **Local findings have explicit review outcomes.** Code-review, standup, and
  backlog proposals can be classified as already fixed, declined, or an external
  tooling failure with a required rationale. Accepting a proposal for work records
  `needs_work` and queues its assignment in the same locked path; it still never
  runs automatically.
- **Loops can file a proposal into the inbox a human already reviews.**
  `POST /api/memory-inbox/ingest` takes one finding from a local loop with a
  stable `source_key` and is idempotent on it, so a loop that reruns daily does
  not refile the same finding, and a proposal already reviewed stays reviewed.
  Filing queues no Slack receipt, because nothing unattended should cause an
  outbound message, and `slack` is not an accepted source, so a local process
  cannot dress its output up as something a person said. The memory view gains a
  From Slack / From loops / All selector, since proposals carry no channel or
  author. A filed proposal can be queued as work through the same control a
  capture uses.
- **A capture can be queued as work.** A Slack capture in the memory inbox can be
  routed to one agent as a queued assignment, with no retyping: the capture text
  becomes the objective, its provenance is recorded on the assignment
  (`source_kind: memory_capture`, `source_ref`), and the row shows the work it
  queued. The capture text is carried into the prompt quoted as untrusted input,
  because it is written by whoever was in the Slack channel. Nothing runs on its
  own; the assignment waits in Work until a human starts it. One capture queues
  work once, and a capture whose assignment was deleted can be routed again.
- **Scheduled loops create reviewable assignments.** A due loop now creates a
  queued assignment (trigger `interval`, one per schedule window) and runs that,
  instead of sending inference straight at the agent. Loop output joins the same
  review, revision and handoff path as manual work, and every assignment records
  how it started: manual, scheduled loop, handoff or revision. One open scheduled
  assignment per agent acts as backpressure, and a window that was created but
  never ran, for example because the Mini was busy, is picked up on the next pass.
- **Unchanged-input suppression for repository loops.** A loop agent whose only
  tools are repository read and git workspace fingerprints its prompt inputs (the
  repository snapshot plus its own configuration). An unchanged fingerprint skips
  the run, records `unchanged_repository_input` with `loop_checked_at`, and does
  not spend the daily budget. It fails open: agents with GitHub or local-memory
  tools, or without a readable repository, always run. Editing an agent clears the
  fingerprint so the next window runs.
- **Loop failure backoff.** Consecutive interval-run failures back an agent off
  exponentially from its own interval, capped at 24 hours, surfaced in the agent
  lane as a failure streak and a retry time.
- **Assignment revisions.** A reviewed assignment can be sent back for another
  attempt as a linked child record, with the version guard preserved.

### Fixed
- **The review inbox's From loops view includes every local proposal source.**
  Backlog steward, code-review, and standup findings now appear together while
  Slack captures remain separate. The active origin is named in the UI and its
  guidance distinguishes local idempotency from Slack receipts and provenance.
- **Studio/MCP send `think: false` by default.** Agent Studio runs through
  `_execute_agent`, plus MCP `aiia_offload` and `aiia_digest`, now pass
  `think: false` to Brain `/v1/chat`. qwen3's hidden reasoning was otherwise
  on and spent most of `max_tokens` (empty or truncated results, ~50s median
  latency). Set per-agent `think: true` to opt back in. The run ledger records
  `done_reason` when Brain returns it.

## [0.6.0] — 2026-09-17

Five months and 159 commits since 0.5.0, in three themes.

**Agent Studio became a working fleet console.** Assignments and typed handoffs,
a durable run ledger with attempt history and measured tokens per run, and human
review of every completed output: accept, reject, or dismiss, with dismissal
kept separate from the verdict. The Map now inspects, tunes and runs agents,
creates handoffs in place, and modulates a whole suite at once, and each agent
can run on its own installed local model.

**A Slack memory loop for the team workspace.** Mentions and a slash command in
allowlisted channels are captured to a local inbox, reviewed in Studio, logged to
Brain memory with provenance, and, on explicit per-memory approval, posted back
with a priority to one private channel. Every other cloud egress stays denied by
air-gap mode, fail-closed, with each denial reported as audit evidence.

**Foundations.** Air-gap mode itself, the Grok Voice Conductor, the unified
`aiia` CLI, an Agent-to-Agent protocol module, the Command Center authenticating
every Brain call, and a run of durability fixes so storage failures roll back
instead of lying.

Per-feature entries follow.

### Added
- **Agent modulation from the Map.** The Map inspector shows an agent's real
  configuration (model, temperature, tokens, tools, skills, repository, suite,
  loop state, persona, last result) and edits model, temperature, max tokens,
  suite and loop settings inline, one `PATCH` per field, with optimistic updates
  that roll back on error. Agents can be run from the Map; a busy Mini reports
  `mini_busy`. Dropping the handoff wire on an agent now creates the handoff in
  place instead of switching tabs; handoff edges can be selected, inspected and
  removed; suites are coloured, filterable, and tunable as a whole from the
  legend. Sprint spec: `docs/SPRINT-agent-modulation.md`.
- **Agent partial update** - `PATCH /api/agents/{id}` changes only the supplied
  fields and returns the full record; unknown fields, explicit nulls and empty
  bodies are refused (`empty_patch`). Enabling a loop without a `loop_task` is
  now refused on `PATCH`, `PUT` and create alike (`loop_task_required`), which
  closes the old `PUT` bypass.
- **Per-agent model** - agents carry `model` (empty means the task-role default,
  backfilled on load). `GET /api/agents/models` lists installed Ollama chat
  models, filters embedding models, and marks the default. Runs send the
  agent's model to the Brain when set, the run ledger records the model used,
  and a model Ollama does not list is refused (`unknown_model`; `503
  models_unavailable` when it cannot be checked).
- **Suite bulk modulation** - `PATCH /api/agent-suites/{suite}/agents` applies
  one change to every member all-or-nothing: any failing member returns `422
  suite_patch_rejected` naming each failure and changes nothing on disk.
  `GET /api/agent-suites` now lists every suite actually in use.
- **Prioritized memory posts** - a capture logged from the Memory log takes a
  `priority` (`low`, `normal`, `high`, `urgent`) and can be marked
  `post_to_slack`. Marked memories are delivered, with their text, to one
  allowlisted channel (`AIIA_SLACK_MEMORY_POST_CHANNEL_ID`) through a durable
  `memory_posts` outbox that claims higher priority first and reuses the
  receipt worker's lease, backoff, rate-limit and permanent-error rules. This
  is a new opt-in egress point, `slack.memory_post`, allowed in air-gap mode
  only with `AIIA_SLACK_MEMORY_POST_ENABLED=1`; `slack.post` stays denied and
  capture receipts still never carry text. Bodies are plain text with
  mentions, channel pings and links neutralized and a 3,000-character cap;
  requesting a post while posting is off is refused before the Brain is called
  (`memory_posting_disabled`). Retry with
  `acknowledgement/retry?kind=memory_post`. Decision recorded as ADR-010.
- **Chat reasoning toggle** - `POST /v1/chat` accepts `think` (`None` keeps the
  model default) and reports `done_reason`, so a caller can turn off qwen3's
  hidden reasoning and tell a truncated or empty answer from a real one.
- **Assignment attempt history** - assignment and downstream handoff panels show
  paged saved attempts with model, duration, original task, output, and failure
  evidence. Applied output is identified separately from review acceptance;
  missing current output and unavailable history remain explicit.
- **Dismiss a settled assignment** - dismissal is its own decision, stored in
  `dismissed_at` and `dismiss_note`, independent of the review verdict. A
  dismissed record leaves the Switchboard attention list but keeps its status,
  error, and `review_status`, so rejected work stays rejected and returns to
  attention with that verdict when restored. Failed runs can be dismissed
  despite having no output to review. Reviewing still requires a completed run
  with a non-empty result; dismissing requires only that the run has settled, so
  queued and running work is refused with `assignment_not_settled`. Both share
  the stale-version guard. `POST /api/assignments/{id}/dismiss`.
  Assignments dismissed by the brief earlier build that overloaded
  `review_status` are split back apart on load, recovering the verdict and the
  original review note. The migration is idempotent and writes once, so the
  stored file never disagrees with what the API serves.
- **Studio Memory log** - a Memory tab lists Mindmoor captures from the Slack
  inbox (unreviewed, logged, dismissed) with search and counts. Logging a capture
  stores it as a Brain fact with Slack provenance (capture ID, channel, author,
  time) through the local `/v1/aiia/remember` path and queues one fixed
  "Logged to AIIA memory" receipt to the original Slack thread via the AIIA app's
  existing outbox. Dismiss and restore keep the record local and send nothing.
  Captured text is never sent outbound. Routes:
  `POST /api/memory-inbox/{id}/promote|dismiss|restore`, `GET /api/memory-inbox?status=`.
- **Studio switchboard** — activity history, agent controls, and a durable local
  run ledger with output inspection. Completed work is reviewed independently
  from execution status; unavailable history remains visibly unknown.
- **Mindmoor Agent Suite** — spec for the first client-isolated Agent
  Studio cluster (shared local `mindmoor` memory namespace, D0–D2,
  typed Handoffs, Mini serial budgets) in
  `docs/MINDMOOR-AGENT-SUITE.md`. Tune-up handoff:
  `docs/HANDOFF-ASTRA-STUDIO-TUNEUP-2026-09-07.md`. Thin scaffold:
  optional `suite` / `memory_namespace` on Studio agents,
  `GET /api/agent-suites`, catalog match by name (no live Mini IDs,
  no runtime JSON). Air-gap and Voice unchanged.
- **Artifact review** — completed assignment outputs can be accepted, rejected,
  or reopened with a saved note. Version checks prevent stale review decisions;
  failed saves preserve the prior decision. The switchboard surfaces failed,
  rejected, and unreviewed work above execution history.
- **Voice Conductor** — first Grok Voice slice on Agent Studio (`:8200`).
  Command Center mints a short-lived xAI ephemeral token (long-lived
  `XAI_API_KEY` stays on the Mini in env or `~/.aiia/keys.json`). The
  dashboard hold-to-talk bar streams speech-to-speech to
  `grok-voice-latest` / voice `eve`. Tools are fail-closed: read agents,
  assignments, handoffs, repo/GitHub status, Mini busy; create an
  Assignment for an existing agent; run/retry queued or failed work
  (`409 mini_busy` honored). Shell, git push/open_pr, file write, and
  Sanction spend are rejected. Without a key the UI shows
  `not_configured` and does not crash. Design + threat model:
  `docs/VOICE-CONDUCTOR.md`.
- **Approval-gated Git writes** on Agent Studio worktrees. After a workspace
  is ready, agents/UI may propose `write_file`, `run_tests`, or `commit`; a
  human approve executes the allowlisted op on the isolated worktree only
  (never the source checkout). `push` and `open_pr` are deferred
  (`op_deferred:push` / `op_deferred:open_pr`).
- **Executable organization spec** — `docs/EXECUTABLE-ORGANIZATION.md`
  defines the v1 increment: Assignments, typed Handoffs, Specialties,
  Agent depth (`D0`–`D4` + `maxDelegationDepth`), and Sanction-gated
  edge firing. Docs-only; no runtime change. Distinct from
  `docs/HANDOFF.md` (Mini ⇄ MacBook session notebook).
- **Air-gap mode** (`AIIA_AIRGAP=1`) — one flag turns the Brain into a
  local-only runtime. Inference, embeddings, retrieval, and memory stay
  on the box; the execution engine (spawns the `claude` CLI) and the
  research loop (web fetch) are force-disabled; registered cloud
  egress points are denied **fail-closed** via the new
  `local_brain/egress.py` guard (Voice Conductor / `xai.realtime` is the
  sole allowlisted exception), and each denied attempt is reported to
  Sanction as audit evidence. Denials reuse each call site's existing
  degradation: journal distillation skips with the raw transcript
  preserved, TTS falls back to macOS `say`, the Slack endpoint returns
  403 `EGRESS_DENIED_AIRGAP`. Outside air-gap, egress is governed by
  Sanction `/authorize/tool` when configured (timeout or transport
  error ⇒ deny); unconfigured installs behave as before.
  - `/health` gains an `airgap` block reporting every governed egress
    point; `aiia status` shows an `AIRGAP=on` line; `aiia doctor`
    reports cloud keys as "configured but inert under AIIA_AIRGAP".
  - `docs/AIRGAP.md` runbook + `scripts/airgap_probe.sh` (deny probes,
    audit-trail check, network-watch commands).
  - `local_brain/tests/test_airgap.py` — config overrides, fail-closed
    decision matrix, Voice Conductor allowlist, call-site degradation.
- **Unified `aiia` CLI** — single command entry point for all AIIA workflows.
  Installs as `aiia` on PATH after `pip install aiia`. Subcommands:
  - `aiia` — show wordmark + quick-start tips
  - `aiia next [--pull] [-n LIMIT]` — surface top stories from Command Center
    ranked by priority × freshness
  - `aiia ask "..."` — one-shot query against Brain API with memory + project
    context auto-loaded
  - `aiia memory list|search|add` — memory CRUD
  - `aiia briefing [--fresh]` — wraps existing `briefing_cli.py` script;
    works alongside the existing `briefing` shell alias
  - `aiia status` — health of Brain API + Command Center
  - `aiia doctor [-v]` — full environment diagnostics: Python version,
    package install, Brain/CC/Ollama reachability, default-model presence
    in Ollama, vault directory writability, disk space, optional API keys.
    Each non-ok finding includes an actionable hint. Exits non-zero on
    blocking issues (Python too old, Ollama unreachable, etc.).
  - `aiia --version` / `aiia --help` — standard CLI behavior
  - Dependencies added: `typer>=0.12`, `rich>=13.0`
  - `[project.scripts]` entry registers the `aiia` command on install
  - Resolves issue #14
- `local_brain/a2a/` — Agent-to-Agent protocol module (Google A2A spec,
  April 2025+ subset). Exposes AIIA's capabilities as A2A-compliant
  endpoints that any A2A client can discover and invoke.
  - `schema.py` — spec-compliant AgentCard, Message, Part, Task,
    TaskStatus, TaskState, Artifact, plus JsonRpc envelope types.
  - `registry.py` — tag-based agent discovery (AND/OR tag queries).
  - `executors/` — AgentExecutor base + SubprocessExecutor (for CLI
    tools), AIIAExecutor (AIIA.ask over A2A), AIIAMemoryExecutor
    (remember / search / recent), AIIAStatusExecutor (live status).
  - `router.py` — FastAPI router mounting `/.well-known/agent.json`
    per-agent discovery cards plus JSONRPC `message/send` method on
    `/a2a/{agent_id}` endpoints.
  - `bootstrap.py` — `register_default_agents()` wires up the
    built-in AIIA + brain-status + subprocess-backed dev agents at
    Local Brain startup.
  - `client.py` — outbound `A2AClient` with agent discovery, tag
    querying, and `send_text()` helper for programmatic A2A calls.
- `local_brain/tests/test_a2a_client.py` + `test_a2a_dev_tools.py` —
  36 tests covering client discovery, JSONRPC wire format, tag
  filtering, subprocess executor safety (arg whitelist, timeout,
  exit handling), memory executor round-trip, and status executor
  response shape.

### Changed
- **"Local memory" retrieves what it claims.** An agent with the Local memory
  tool now gets up to six real memories with their ids (1,500 characters at
  most), filtered by `memory_namespace` when set, injected as untrusted data.
  Any failure injects "Local memory was unavailable for this run" instead of
  claiming retrieval that did not happen.
- **Air-gap and Slack docs corrected** - `docs/AIRGAP.md` documents both
  conditional exceptions (`slack.capture_ack`, `slack.memory_post`) and keeps
  "do not add to the frozenset"; `docs/SLACK-PERFORMANCE-LABS.md` resolves its
  contradictory scope statements and states the memory-post policy change
  plainly.
- **Overview RUN buttons** — activity rows can rerun their recorded task with
  the agent's current configuration. Controls disable while the Mini is busy;
  persistent feedback shows completion or failure without automatic retries.
- **Air-gap Voice Conductor exception** — `AIIA_AIRGAP=1` still denies every
  registered cloud egress point except `xai.realtime`. Studio/PWA Voice
  Conductor can report `connected` when a key is present and mint an
  ephemeral xAI token; journal distill, whisper, Slack, TTS, research
  fetch, and Claude Code stay fail-closed. Allowlist is
  `AIRGAP_ALLOWED_EGRESS` in `local_brain/egress.py` — do not expand it.
  Docs: `docs/AIRGAP.md`, `docs/VOICE-CONDUCTOR.md`.

### Fixed
- **qwen3 thinking could consume the whole output budget.** With thinking on by
  default, a capped `/v1/chat` call could spend every token on hidden reasoning
  and return `done_reason=length` with empty content. That is how the
  2026-09-17 standup brief came back empty. Callers can now disable thinking
  (see Added) and see the stop reason.
- **Command Center authenticated its Brain calls** - eleven proxies to
  `/v1/aiia/*` routes omitted the API key and silently received 401 whenever
  `LOCAL_BRAIN_API_KEY` was set. Console chat and streaming chat, the Mind memory
  browser, memory delete, teach, session-start, the AIIA status tile, the morning
  check-in WIP and sessions panels, and both story-indexing calls were affected;
  each degraded quietly to an empty list, `status: unknown`, or a swallowed
  fire-and-forget rather than an error. All now send `AIIA_HEADERS`, as does the
  shared `get_aiia_client()` factory. `test_brain_proxy_auth.py` asserts the
  invariant statically so a new proxy cannot reintroduce it.
- **Assignment output reconciliation** - durable attempt IDs tie saved agent
  output to the exact assignment run. Startup and explicit recovery restore
  assignment/handoff state without inference; repeated recovery preserves review
  decisions. Studio exposes pending recovery and errors instead of silent loss.
- **Assignment durability** — every assignment and handoff mutation is one
  atomic write with exact in-memory rollback on storage failure; the API returns
  503 and starts no inference when persisting the start fails. Restart recovery refuses to boot if it cannot
  persist. Retention never evicts running, queued, or handoff-linked records and
  rejects creation at capacity instead. Handoff context carries the full
  artifact; oversize results are rejected, never clipped.
- **Agent persistence and restart recovery** - failed definition changes roll
  back in memory and return visible storage errors. Run starts persist status
  and loop accounting together before inference. Interrupted agents restart in
  error with loops paused for operator review; uncertain work is not replayed.
- **Switchboard history recovery** — completed output is atomically saved with
  pending ledger entries before SQLite insertion. Ledger outages no longer turn
  successful assignments into empty failures; pending entries survive cache
  eviction, agent deletion and restart, and replay by stable run ID without
  another inference. History read failures return 503 instead of appearing empty.
- **Switchboard capability labels** — agents without a repository display
  "No repository" rather than implying local memory is available.
- **Empty agent output is a failed run.** `_execute_agent` (manual, interval, and assignment) now records `error=empty_agent_result`, broadcasts `failed`, and returns HTTP 502 instead of treating blank model content as success. Activity Overview / Needs Attention surface the failure.
- **Agent map collisions no longer bury click targets.** Completed assignments are hidden by default (toggle to show). `studio_layout` reconciles persisted positions into free lanes so a representative fleet has unique hit targets at 1280×800 and 1440×900.

### Removed
- **Dead `POST /v1/aiia/slack` route.** It imported `local_brain.slack_client`,
  a module never committed to this repository, so it could only ever return the
  air-gap denial or a 500. The `slack.post` egress point stays registered and
  denied in air-gap mode; `scripts/airgap_probe.sh` and `tests/test_airgap.py`
  no longer depend on the route.

### Security
- arXiv Atom feeds in the literature loop are parsed with `defusedxml`
  (new dependency) instead of stdlib `xml.etree`.
- The file-index content hash marks MD5 `usedforsecurity=False` (it is
  a change-detection key, not a security primitive).

## [0.5.0] — 2026-04-15

### Added
- `GET /v1/autonomy/status` — new endpoint reporting Phase 2 autonomy
  state. Returns the master switch level, per-loop enablement (gated on
  `level == "phase2"` AND the per-flag attribute, so reporting can't
  lie when the master switch is downgraded at runtime), runtime metrics
  read from `command_center/task_data.json` (last_run, last_result,
  run_count, fail_count), the active policy snapshot (proactive
  business hours, gated_downgrade cutoff, self_healing service count,
  memory_quality thresholds), and the safety boundaries
  (forbidden_files, forbidden_actions). Degrades gracefully on a
  malformed `task_data.json` mid-write rather than 500-ing.
- `local_brain/tests/test_autonomy_endpoint.py` — 5 tests covering the
  phase2 response structure, the level-gates-flags regression, runtime
  state reads from `task_data.json`, malformed-JSON resilience, and the
  503 response when `_config` is None.
- `local_brain/autonomy/` — Phase 2 autonomy package with four proactive
  modules, all disabled by default and gated behind
  `AIIA_AUTONOMY_LEVEL=phase2`:
  - `ProactiveStoryExecutor` — auto-decomposes and queues P0/P1 stories
    at SUPERVISED tier, outside configurable business hours, behind an
    optional production health probe (`AIIA_PROACTIVE_HEALTH_CHECK_URL`).
    Empty health URL = gate skipped.
  - `GatedDowngradePolicy` — promotes stale low-severity GATED actions
    to SUPERVISED after a configurable cutoff (default 48h). Writes a
    `tier_override` on the live action so the execution loop picks it
    up. Dangerous action types (deploy_production, delete_data,
    modify_secrets, review) are never auto-downgraded regardless of age.
  - `SelfHealingMonitor` — probes services listed in
    `AIIA_SERVICES_CONFIG` (JSON file), tracks consecutive failures
    per service, and creates deduped tech_debt actions after 2+ failures.
    Ships with an empty service list — operators must opt in.
  - `MemoryQualityLoop` — consolidates, dedups, and LLM-scores memories
    from `decisions`/`patterns`/`lessons`, promoting high-scoring entries
    to the ChromaDB knowledge store. Budget-gated and stateful via a
    local promoted-IDs file so re-runs are idempotent.
- `local_brain/config.py::AutonomyConfig` — dataclass holding all
  autonomy flags, timezones, thresholds, monitored services, and hard
  safety boundaries (forbidden files/actions that autonomy can never
  override).
- `local_brain/tests/test_autonomy.py` — 32 tests covering enable/disable
  gating, business-hours timezone handling, stale-action promotion with
  tier_override verification, ActionQueue kwarg regression, empty
  services-list safety, memory quality state persistence, and LLM score
  parsing edge cases.

### Changed
- `local_brain/config.py` — `LocalBrainConfig.autonomy` now auto-populated
  from `AIIA_AUTONOMY_LEVEL`, `AIIA_AUTONOMY_MAX_SEVERITY`,
  `AIIA_BUSINESS_HOURS_TZ`, `AIIA_PROACTIVE_HEALTH_CHECK_URL`, and
  `AIIA_SERVICES_CONFIG` at startup. Defaults are safe — phase1 keeps
  the existing behavior.
- `.env.example` — new "Phase 2 Autonomy" section documenting all env
  vars with safe defaults and sample values.
- `scripts/security_scan.sh` — seven-scanner local security suite
  (trufflehog, trivy, bandit, semgrep, shellcheck, hadolint, pip-audit).
  Writes per-scanner JSON + a human summary to `./security-reports/`,
  exits non-zero on new findings, and prunes reports older than 30 days.
  Supports `--quick` for a secrets+deps-only subset. Missing scanners
  are skipped gracefully so the suite runs with whatever is installed.
- `scripts/filter_security_baseline.py` — baseline filter that diffs
  raw scanner output against `.security-baseline.json` and counts
  only genuinely new findings. A run with all hits baselined is a PASS.
- `.security-baseline.json` — accepted-findings list (starts empty);
  schema and workflow documented in `docs/security.md`.
- `.trufflehog-exclude` — path-exclusion list for the secret scanner,
  pre-populated with `.env.example` and `security-reports/`.
- `docs/security.md` — end-to-end guide covering the scan suite,
  installing each scanner, the baseline schema, adding accepted
  findings, and CI/launchd integration examples.
- `local_brain/vault_paths.py` — centralized Obsidian vault path
  resolution. Replaces five inconsistent per-file implementations of
  `OBSIDIAN_VAULT_DIR` lookup. New three-tier fallback chain: env var
  → `~/Documents/AIIA` (if exists) → `~/.aiia/vault`. Every consumer
  (config, obsidian bridge, vault compiler, wiki linter, MOC generator)
  now imports `vault_dir()` from this helper, so migrating the vault
  is a one-line env change instead of a multi-file edit.
- `local_brain/tests/test_vault_paths.py` — 10 tests covering env var
  resolution, tilde expansion, visible-default detection, hidden
  fallback, and path type correctness.

### Changed
- `local_brain/config.py` — `LocalBrainConfig.vault_dir` now resolves
  via `local_brain.vault_paths.vault_dir()` instead of an inline env
  var read.
- `local_brain/scripts/{obsidian_bridge,vault_compiler,wiki_linter,moc_generator}.py`
  — migrated to import `vault_dir()` from the helper. No behavior
  change for operators who already set `OBSIDIAN_VAULT_DIR`.

### Removed
- Hardcoded `Path.home() / "Documents" / "Eric's AIIA"` personalization
  in `obsidian_bridge.py`, `vault_compiler.py`, `wiki_linter.py`, and
  `moc_generator.py`. The visible-default location is now the generic
  `~/Documents/AIIA`. This was a sanitization miss from v0.4.0 that
  slipped past the initial scrub pass.

## [0.4.0] — 2026-04-10

### Added
- `pyproject.toml` as the single source of truth for the installable Python
  package. Declares Apache-2.0 metadata, Python ≥ 3.10, all runtime deps from
  `requirements.txt`, and a `dev` extra for `ruff`, `pytest`, and `mypy`.
- `local_brain/__version__.py` — single-line module that every runtime
  component (local_api, command_center) reads for its version string.
- `CHANGELOG.md` (this file).
- `SECURITY.md` — vulnerability disclosure process with supported-version
  table and a security@ contact.
- `CODE_OF_CONDUCT.md` — Contributor Covenant v2.1.
- `.github/PULL_REQUEST_TEMPLATE.md` — standard checklist for contributors.
- `.github/workflows/ci.yml` — GitHub Actions CI that runs ruff format + lint,
  pytest collection, and a **sanitization guard** that fails the build if any
  of a known list of proprietary references is reintroduced.

### Changed
- **Unified version across all components.** Previously the brain API pinned
  `0.3.0`, the command center pinned `2.1.0`, and the dashboard pinned
  `0.0.0`, while only `v0.1.0` was git-tagged. All of these now roll forward
  into a single `0.4.0` release. The pre-release `2.1.0` command-center
  number was never published and has been merged into the unified version —
  anyone who was tracking it should read `0.4.0` as its successor.
- `local_brain/scripts/daily_report.py` and `syntax_checker.py` no longer
  hardcode a product → category classification map. The classifier now loads
  from the `AIIA_PRODUCT_MAP` environment variable (path to a JSON file
  mapping `{"product-name": "category"}`). When unset, `platform`, `root`,
  and `shared` collapse into a `Platform` category and everything else
  becomes `Other`.
- `local_brain/command_center/server.py` — `_DEFAULT_PRODUCTS` was already
  generic; `FUTURE_PRODUCTS` is now empty and populated from
  `AIIA_FUTURE_PRODUCTS_CONFIG` env var. The `AGENTS` list was reduced to
  the canonical `conductor` / `fast` / `rlm` / `finance` / `legal` set with
  no tenant-specific routers or specialists.
- `local_brain/README.md` — architecture diagram and 5-filter priority
  framework are no longer written as if for one specific company's
  customers; they describe the framework in generic terms.
- Command Center static HTML (`dashboard.html`, `work.html`, `console.html`)
  — product selectors, constellation graph, topology map, and
  `COMPONENTS` / `SERVICES` / `PRODUCT_COLORS` lists rewritten around
  AIIA's own services (Local Brain API, Command Center, MCP Server,
  Ollama Bridge) instead of a fixed tenant list.

### Removed
- Residual references to specific products and clients that leaked into the
  public repo when it was carved out of the private monorepo, including
  product cards, constellation graph nodes, category maps, and one
  real person's name that appeared in a product description.

### Security
- Ran a repo-wide scrub for proprietary strings. The CI sanitization guard
  added in this release will fail the build if any of them reappear in
  future pull requests.

## Between 0.1.0 and 0.4.0 (unreleased development)

This window of work was merged to `main` but never tagged. The highlights
that landed during it:

- **EQ brain port** — full persistent memory stack moved into
  `local_brain/eq_brain/`: structured memory, knowledge store, supermemory
  bridge, vault writer, session indexer, recursive engine, story prioritizer,
  morning briefing generator.
- **Story runner** — `local_brain/story_runner/` for decomposing backlog
  stories into action queues with safety-gated execution.
- **Execution engine** — `local_brain/execution/` with strategies, verifiers,
  git ops, and a subprocess pool.
- **Metered cloud sync** — quality-scored push from local memory to
  Supermemory with budget enforcement (`TokenLedger`) and dedup.
- **Dashboard (React + Vite)** — new React 19 front-end scaffolded in
  `dashboard/`, alongside the existing static HTML command center.
- **Geometric story prioritization** — vector-based scoring on top of the
  additive 5-filter weighting.
- **Background task safety** — hardened async task lifecycle and error
  handling across all runners.
- **Expanded APIs** — new FastAPI routes in `local_api.py` and additional
  MCP tools in `mcp_server.py`.
- **Model upgrades** — Ollama model selection parameterized; default model
  recommendations moved from a single hardcoded choice to configurable.
- **Obsidian bridge** — vault writer exports memory and notes as
  Obsidian-compatible Markdown for cross-tool reading.
- **Scan and sync automation** — nightly security scanning (bandit,
  semgrep, trivy, trufflehog, shellcheck, hadolint) and memory sync via
  the `brain` CLI and launchd plists.

## [0.1.0] — 2026-02

### Added
- Initial public release of AIIA Local Brain.
- FastAPI service on port 8100 for memory, knowledge, and Ollama routing.
- Command Center dashboard on port 8200.
- MCP server integration for Claude Code.
- Apache 2.0 license.
