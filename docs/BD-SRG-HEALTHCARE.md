# Health-tech vendor research lane (`srg-healthcare`)

A **disabled** segment bot for digital-health startups and health-tech vendors
with an engineering gap. It is not the existing `healthcare` bot (regional
employers and public bodies) and not the existing `srg` client-bd bot.

The lane only **proposes** packets. It does not send outreach, write a CRM, or
write Managed Leads. This change does not flip live BD config, the kill switch,
`AIIA_AIRGAP`, or `AIRGAP_ALLOWED_EGRESS`.

## What ships in git

- Bot id `srg-healthcare`, tenant `synthetic-srg-healthcare`, `enabled: false`
  in `local_brain/command_center/config/bd_roster.v1.json`.
- Schema: [schemas/bd-icp.v1.json](schemas/bd-icp.v1.json).
- Placeholder ICP and suppression with fake names:
  [examples/bd-icp/srg-healthcare.example.icp.json](examples/bd-icp/srg-healthcare.example.icp.json)
  and
  [examples/bd-icp/srg-healthcare.example.suppression.json](examples/bd-icp/srg-healthcare.example.suppression.json).
- Isolation: each bot loads only files whose `bot_ids` is **exactly** that bot.
  Optional `tenant_ids` must match the bot's tenant. Suppression lists are never
  merged across lanes.

Studio's Research **Show** menu lists every bot, including this disabled
lane (marked `· disabled` until enabled). Labels come from operator-private
`display_name` or `label` on the ICP or the operator roster copy. Git falls
back to `Healthcare (srg-healthcare)` vs `Healthcare (healthcare)` so the two
healthcare lanes cannot collapse into one generic name. Do not put a real
client or company name in git.

The existing `healthcare` bot still loads `~/.aiia-private/bd-icp/healthcare/`
(or `AIIA_BD_ICP_DIR/healthcare/`). Its do-not-prospect list applies only to it.

## Enable on the Mini (owner-approved, separate step)

Do **not** edit the repo roster into live mode from this PR. Copy the live
operator config, then:

1. Keep `AIIA_AIRGAP=1`. Do not add tools to `AIRGAP_ALLOWED_EGRESS`.
2. News and Jev stay on the existing exceptions:
   `AIIA_NEWS_ENABLED=1` and `AIIA_SIGNALS_ENABLED=1` (already required for other
   BD lanes). No new keys.
3. Create a **private** folder outside git, mode `0700`:

   ```text
   ~/.aiia-private/bd-icp/srg-healthcare/
   ```

   Or set a per-bot absolute path in the **operator** roster copy:

   ```json
   "id": "srg-healthcare",
   "icp_dir": "/absolute/operator-private/srg-healthcare-icp"
   ```

   Files live directly in that folder (`*.icp.json`, `*.suppression.json`), not
   in a nested bot-id directory. Copy the placeholder examples, then replace the
   fake customer and organization names with the private list. Set
   `display_name` (or `label`) on the ICP **or** the operator roster copy to the
   human-readable Studio name for this lane. Never commit those files. The
   example ships `"display_name": "Healthcare (srg-healthcare)"`.
4. `bot_ids` must be exactly `["srg-healthcare"]`. Add
   `"tenant_ids": ["synthetic-srg-healthcare"]` until an approved tenant binding
   exists. Replay still requires a `synthetic-` tenant prefix.
5. In the operator roster copy only: set `"enabled": true` on `srg-healthcare`.
   Leave `"schedule": { "enabled": false }` and `schedule_enabled` until the
   standing cadence should rotate this lane. Restart Command Center after the
   file change.
6. Confirm `/api/bd/snapshot` shows `srg-healthcare` with `icp_loaded: true`,
   `enabled: true` (if you flipped it), `suppression_count` as a number only,
   and `yield_today` zeros until the first run. Confirm `healthcare`
   `suppression_count` is unchanged.

Live tenant binding, if ever approved, is a later config edit. This lane does
not take a Managed Leads contract.

## Signal sources

| Adapter | Status | Why |
|---|---|---|
| `google_news_rss` | Available when `AIIA_NEWS_ENABLED=1` (existing `news.fetch` → `news.google.com`) | Funding, HITRUST/SOC 2, new CTO, hiring, and CMS-0057-F **mentions in news headlines**. Not a job board or cap table. |
| `job_boards` | `data_unavailable` | Greenhouse, Lever, LinkedIn, and Indeed pages need `web.fetch` or a jobs API key. Would widen egress or add a key. |
| `funding_databases` | `data_unavailable` | Crunchbase/PitchBook need a paid key and new egress. SEC EDGAR would need `web.fetch`. |

Snapshot `bots[].sources` lists these. Provider failures stay `data_unavailable`;
the lane never invents an empty market.

## Offer fit

Each proposed packet for this lane includes `offer_fit` (`offer`, `reason`,
optional `family`) so Desk can show which offer the public signal maps to and
why. Mapping is keyword scoring against the private ICP `offers` list (or the
shipped defaults). It is not buying intent.
