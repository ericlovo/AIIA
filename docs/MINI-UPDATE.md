# Mac Mini official update path

The production Brain checkout on the Mac Mini is `~/aiia-brain/AIIA-public`
on `main`. Merging to GitHub does not deploy the Mini. Green CI does not
deploy the Mini.

Two scheduler tasks touch that checkout:

- **`repo_sync`** (every 6 hours) — fetch origin, report how far HEAD is
  behind `origin/main`, re-index HEAD. Fetch-only unless
  `AIIA_REPO_SYNC_PULL=1`. Does not restart launchd.
- **`self_deploy`** (every 15 minutes, **off by default**) — opt-in
  fast-forward of `origin/main` between BD research slots, install if
  lockfiles changed, `launchctl kickstart` of `com.aiia.brain`, verify
  `/health`, `:8200/api/health` and `/api/bd/snapshot`, roll back on
  failure. This is the safe merge-to-Mini path once enabled.

Do not also run `scripts/mini-deploy.sh` as a LaunchAgent, and do not
install a separate hub poller. `self_deploy` is the Command Center
scheduler task. Keep `AIIA_REPO_SYNC_PULL` unset when `self_deploy` is on.

## Default: fetch-only

`repo_sync` runs `git fetch origin`, then:

1. Records the checkout's HEAD **before** any further git work.
2. Reports how far that HEAD is behind `origin/main` (`git rev-list --count HEAD..origin/main`).
3. Re-indexes files that changed between the last indexed SHA and **current HEAD**.
4. Leaves HEAD where it is. Fetch-only must not fast-forward, merge, or reset.

The task summary reports real HEAD movement this run (before SHA → after SHA,
or "did not move"). The stored `last_commit_sha` is only the last *indexed*
HEAD. A stale stored SHA is not a deploy gap: if HEAD is already at
`origin/main`, the summary says HEAD did not move even when indexing catches up.

## Opt-in pull

Set `AIIA_REPO_SYNC_PULL=1` in the Command Center / Brain environment to allow
a fast-forward of `origin/main`. Anything other than `1` stays fetch-only.

When pull is enabled, `repo_sync`:

1. Refuses if the tree has **tracked** changes (`git status --porcelain --untracked-files=no`). Untracked runtime files do not block a pull.
2. Refuses if `git pull --ff-only origin main` cannot fast-forward.
3. After a successful pull, GETs Brain `/health` on port 8100 (`AIIA_URL`, default `http://localhost:8100`).
4. Writes the old SHA, the new SHA, and the verify result into the task summary.

A failed `/health` verify **fails the task**. `repo_sync` does not restart
launchd, kickstart Brain, or otherwise auto-recover. Fix or restart by hand,
then confirm `curl -fsS http://127.0.0.1:8100/health`.

## What this is not

- It is not a merge-to-live hook. Default `repo_sync` does not move HEAD.
- It does not install Python packages, build `dashboard/dist`, or rewrite
  launchd plists.
- It does not treat GitHub merges, green Actions, or a stored SHA gap as proof
  that the Mini is running the new revision.
- `scripts/mini-deploy.sh` is a leftover helper. It is not the Command
  Center scheduler. Do not run it as a silent deploy alongside `repo_sync`
  or `self_deploy`.

## After an intentional pull

1. Confirm HEAD: `git -C ~/aiia-brain/AIIA-public rev-parse --short HEAD`
2. Confirm the listener is the repo Brain, not a packaged binary:
   `lsof -nP -iTCP:8100 -sTCP:LISTEN`
3. Confirm health: `curl -fsS http://127.0.0.1:8100/health`
4. Restart Brain / Command Center yourself if the new revision must be loaded
   into the running processes. `repo_sync` will not do that.

## Opt-in self-deploy (`AIIA_SELF_DEPLOY=1`)

Default **off**. Exact `"1"` only. Dry-run: also set `AIIA_SELF_DEPLOY_DRY_RUN=1`
(checks and records, no pull, no install, no kickstart).

When enabled, each tick:

1. `git fetch origin` using credentials already configured for that checkout.
2. Refuses (Studio item + digest line + task failure) if the branch is not
   `main`, if there are **tracked** changes, or if local commits sit ahead of
   `origin/main`. It never hard-resets away local work, never force-pushes,
   and never discards a dirty tree.
3. Waits for a BD slot gap: weekdays 08:00–18:00 America/Chicago, slots on
   `:00`/`:30`. Outside those hours, or between slots with no leased/running
   job on `/api/bd/snapshot`, it may proceed. It does not read or write BD
   live config or the kill switch.
4. `git pull --ff-only origin main`. If lockfiles / `pyproject.toml` changed,
   `pip install -e ".[dev]"` (and `npm ci` when a node lockfile changed).
5. Detached `launchctl kickstart -k gui/$(id -u)/com.aiia.brain`, then
   verifies Brain `/health`, Command Center `/api/health`, and
   `/api/bd/snapshot`.
6. On verify failure, `git reset --hard` **only** to the SHA this tick
   fast-forwarded from (tree still clean), reinstalls if needed, kickstarts
   again, and verifies.
7. Records the attempt under `~/.aiia/self-deploy/attempts.jsonl` (override
   `AIIA_SELF_DEPLOY_LOG`), files a Studio inbox row (`self_deploy`), and
   the 07:40 digest prints one line: deployed sha, rolled back, or blocked
   with a reason.

`AIIA_AIRGAP` stays `1`. This path does not widen `AIRGAP_ALLOWED_EGRESS`.

### Enable on the Mini

1. Merge this change and hand-restart once so the new task is loaded:
   `launchctl kickstart -k gui/$(id -u)/com.aiia.brain`
2. Confirm fetch already works: `git -C ~/aiia-brain/AIIA-public fetch origin`
3. Keep `AIIA_AIRGAP=1` in the launchd / `start_aiia.sh` environment.
   Do not set `AIIA_REPO_SYNC_PULL`.
4. Dry-run first: add `AIIA_SELF_DEPLOY=1` and `AIIA_SELF_DEPLOY_DRY_RUN=1`,
   kickstart, then read the Self Deploy task output and
   `~/.aiia/self-deploy/attempts.jsonl`.
5. Live: remove `AIIA_SELF_DEPLOY_DRY_RUN`, keep `AIIA_SELF_DEPLOY=1`,
   kickstart.

### Disable / roll back

1. Unset `AIIA_SELF_DEPLOY` (and `AIIA_SELF_DEPLOY_DRY_RUN`) in the Brain
   environment and `launchctl kickstart -k gui/$(id -u)/com.aiia.brain`.
   The task stays registered but no-ops.
2. Automatic rollback already restored the previous SHA if a verify failed.
3. Manual restore of a known-good revision, only if you must:
   `git -C ~/aiia-brain/AIIA-public rev-parse HEAD` (record it), then
   `git -C ~/aiia-brain/AIIA-public reset --hard <known-good>` and kickstart.
   Do this only on a clean tree you intend to discard.
