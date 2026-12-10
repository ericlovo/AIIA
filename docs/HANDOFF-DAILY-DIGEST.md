# Daily Digest — Mini enablement

Studio build-out item 2. One scheduled digest with optional Slack lead highlights, then **product status**
(shipped / blocked / waiting on you), then a **Customers** block in the same
form, then a short **Needs a decision** list, then a compressed agent/loop
footer. Repo, CI, and Mindmoor drift collectors from #104 still feed those
lines. There is no second `daily_digest` task, no 12:00 UTC cron, and no
dedicated digest agent. Draft PRs **#52**, **#47**, and **#106** were not
touched.

## Schedule

Built-in task `daily_digest` fires **daily at 07:40 America/Chicago**.
Daily Brief stays at 07:00 Chicago. Catch-up after a restart is at most
once per local day. Jobs shows `daily 07:40 America/Chicago`.

## Optional private Slack leads

The existing post can lead with up to three dated opportunities across
permitted workspaces. Each line links to public evidence and the exact
record for manual review. No lead content enters the digest inbox, a
model prompt or an outreach queue. A source date describes the evidence.
Check the live deadline and eligibility before acting.

On the Mini this requires the existing managed_leads.read egress exception,
`AIIA_MANAGED_LEADS_READ_ENABLED=1`, and the configured private Slack
destination. The owner-only file `~/.config/aiia/lead-brief.json` (0600)
contains `teamId`, `channelId` and a `readers` map of workspace IDs to
separate read tokens. Keep tokens outside the repository. The server binds
each token to the same workspace and destination and rechecks reader access.
Confirm private channel membership before enabling and after changes.
The channel binding does not enumerate Slack members.

A missing file or disabled grant leaves the original post intact. A failed
read skips that workspace. Remove the file to disable future reads, and
revoke grants server-side when rotating readers. Check pending outbox
entries separately if the audience changes.

## What it reads

Products, customers, and GitHub slugs come from checked-in
`config/digest_products.json` (override with `AIIA_DIGEST_PRODUCTS`).
Default products: AIIA, Mindmoor (production / alumni drift), Sanction, MIA,
Morrow. All five have configured GitHub slugs. Default customers: That's Right
Sweetie (TRS), Alumni Nations, Smart Medical. Missing mappings stay blank;
Smart Medical is consulting-only. Never invent a repo, agent, or branch.

For each configured mount the digest reuses the #104 collectors: open / merged
PRs, failing CI on `main`, merge conflicts, check state, and Mindmoor
`production` / `alumni` behind `main` (`git rev-list --count <branch>..main`).
No `git fetch`. GitHub reads reuse the existing `gh api` GET adapter. No new
egress, no AIRGAP change. A missing or unreadable checkout becomes
`no repo mounted` or `repo unreadable` on that product line — it does not
fail the digest.

Studio agents map onto products via `suite`, `memory_namespace`, `repo` /
`repo_id`, or optional `handles` / `kind` when present (#106). Those fields
are optional; a legacy agent without them still maps from suite or repo.

GitHub remotes with HTTPS userinfo (`x-access-token@github.com`) still
resolve to `owner/repo` only. The token never enters a digest line.

## Output

One inbox row per Chicago date (`digest:<date>`), optionally posted
through the memory-post outbox. The inbox row keeps the fuller
`shipped | blocked | waiting on you` layout (empty segments print `none`).
The Slack post is a separate morning-note body: text only, no buttons,
Slack mrkdwn enabled for `digest:` posts.

When configured, the post can open with up to three private lead highlights
(see Optional private Slack leads). It then leads with a one-line count of
decisions (and how many are new since yesterday when a prior snapshot exists),
then a day-over-day delta, then decisions and blockers. Each bullet is a plain action with one link — the
assignment, inbox row, scheduled task, bot, or pull request — and an age
(`3h`, `2d`, `stale 5d` after three days). Studio links use the catalog's
optional HTTPS `studio_url`. An assignment's client determines its customer
label. Unscoped work uses the agent's product. Several proposed changes in
one report appear as one choice. Failed checks name the first failing tests
and link to the run. After a retry, the current result and scoped
acknowledgments determine whether the run still needs attention.
Proposal counts exclude explicitly marked QA-only or do-not-merge options.
Proposal lists over 72 hours old carry their report date and a link to reconcile
the remaining work. Proposed watch cadences are labeled as proposals. An explicit
handoff to an external schedule supersedes older requests to start that watch.

Recent merges appear under verified deployment, provider-reported production
deployment, or merged without deployment evidence. Open PRs can show a pending
review request or an update in the last 24 hours. Every decision is listed.
Other sections fill the remaining slots (about twelve bullets total) and the
footer names how many were left out of each (`2 more blocked · More in Studio`).
Drafts, held PRs, maintenance, routine checks, synthetic QA, and backlog stay in
Studio. Incomplete repo coverage names the repo, the reason, and a next step, or
is omitted when nothing can be done. A quiet day with complete repo coverage
gets one sentence.

The scheduled digest allows 60 seconds for repository collection. Interactive
Studio reads retain their five-second budget. Delivery still uses one outbox
entry per Chicago date.

Quiet/green product days still print the three inbox segments with
`none`. They do not open a Work item and do not record a `quiet_clear`
loop check.

## Mini after merge

1. `git pull` on the Brain checkout (this repo). Do not rebase or merge
   draft PRs #52 / #47 / #106.
2. Restart Command Center so the built-in task is registered.
3. Optional smoke: `POST /api/tasks/daily_digest/run` and confirm Jobs
   plus the inbox (and Slack, when memory posts are configured) show
   today's product-status body.

No seed script. Leave `agent_data.json` uncommitted. No new
dependencies, no secrets, no AIRGAP / Sanction policy changes.
