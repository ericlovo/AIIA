"""Durable, unreviewed idea captures; separate from confirmed Brain facts."""

import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .idea_attention import ATTENTION_LANES, ATTENTION_SQL, classify_idea, new_idea_lane

IDEA_STATUSES = ("unreviewed", "promoted", "dismissed")
# Highest first; list sorting and memory post delivery both use this order. The rank
# expression is formatted only with literal column names, never caller input.
PRIORITIES = ("urgent", "high", "normal", "low")
PRIORITY_RANK = "CASE {} WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'normal' THEN 2 ELSE 3 END"
IDEA_SORTS = ("newest", "priority")
# One inbox holds two different things. Slack captures are what a person said;
# these are what an unattended loop proposed. The filter name is what the console
# asks for when it wants every local source at once rather than one loop.
LOCAL_PROPOSALS_FILTER = "local_proposals"
LOCAL_PROPOSAL_SOURCES = (
    "backlog_steward",
    "code_review",
    "standup",
    "public_signals",
    "digest",
    "self_deploy",
)
PROPOSAL_SOURCE_SQL = "ideas.source IN (" + ",".join("?" for _ in LOCAL_PROPOSAL_SOURCES) + ")"
REVIEW_OUTCOMES = ("needs_work", "already_fixed", "declined", "external_failure")
# A row that was closed before outcomes existed, or promoted without a work
# verdict, has no outcome. It is reported under its own name. Folding it into
# "declined" would invent a judgement nobody made, and would make a loop look
# worse the older its findings are.
UNCLASSIFIED = "unclassified"
REVIEW_BUCKETS = ("open", *REVIEW_OUTCOMES, UNCLASSIFIED)
# An accepted proposal keeps status `unreviewed` and carries an assignment, so
# "still waiting for a person" is the absence of both a claim and an outcome.
REVIEW_BUCKET_SQL = """CASE
    WHEN ideas.status='unreviewed' AND ideas.assignment_id='' AND ideas.review_outcome=''
        THEN 'open'
    WHEN ideas.review_outcome='' THEN 'unclassified'
    ELSE ideas.review_outcome
END"""
MAX_REVIEW_WINDOW_DAYS = 90
# Receipt kinds map to fixed tables; never interpolate caller strings into SQL.
# Queries below carry `# nosec B608` for that reason: the only interpolated
# identifiers are these literal table names, and every value is bound through `?`.
RECEIPT_TABLES = {"capture": "capture_receipts", "promotion": "promotion_receipts"}
RECEIPT_COLUMNS = """(
    idea_id TEXT PRIMARY KEY, thread_ts TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt REAL NOT NULL DEFAULT 0, lease TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '', slack_ts TEXT NOT NULL DEFAULT ''
)"""
# Approved memory posts: the body is the text snapshot a human approved at promote
# time, keyed by memory so one Brain fact is posted at most once.
MEMORY_POST_COLUMNS = """(
    memory_id TEXT PRIMARY KEY, idea_id TEXT NOT NULL UNIQUE,
    channel_id TEXT NOT NULL, priority TEXT NOT NULL, body TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt REAL NOT NULL DEFAULT 0, lease TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '', slack_ts TEXT NOT NULL DEFAULT ''
)"""
# Files attached to a capture mention. Slack sends only metadata in the event; the
# bytes are fetched later by the file worker, saved under the capture, and an
# excerpt is appended to the idea text so the capture reads in the inbox.
CAPTURE_FILE_COLUMNS = """(
    file_id TEXT PRIMARY KEY, idea_id TEXT NOT NULL,
    name TEXT NOT NULL, mimetype TEXT NOT NULL, size INTEGER NOT NULL DEFAULT 0,
    url TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0, next_attempt REAL NOT NULL DEFAULT 0,
    lease TEXT NOT NULL DEFAULT '', error TEXT NOT NULL DEFAULT '',
    path TEXT NOT NULL DEFAULT '', chars INTEGER NOT NULL DEFAULT 0
)"""
FILE_STATUSES = ("pending", "fetching", "done", "failed")
FILE_PUBLIC_COLUMNS = ("file_id", "name", "mimetype", "size", "status", "error", "chars")
IDEA_TEXT_LIMIT = 8_000
# Appended when a file's excerpt is cut to fit the idea budget. A capture with
# several attachments must still store something for every file.
FILE_EXCERPT_TRUNCATED = "\n[truncated]"
FILE_EXCERPT_OMITTED = "excerpt omitted; over budget"
IDEA_REVIEW_COLUMNS = (
    "memory_id",
    "memory_category",
    "review_note",
    "reviewed_at",
    "review_outcome",
)
IDEA_POST_COLUMNS = {
    "attention_lane": "TEXT NOT NULL DEFAULT 'legacy'",
    "priority": "TEXT NOT NULL DEFAULT 'normal'",
    "post_requested": "INTEGER NOT NULL DEFAULT 0",
    # The assignment a human routed this capture to, so one capture queues work once.
    "assignment_id": "TEXT NOT NULL DEFAULT ''",
}
IDEA_SELECT = (
    "SELECT ideas.*,c.status AS acknowledgement_status,"
    "c.error AS acknowledgement_error,c.slack_ts AS acknowledgement_ts,"
    "p.status AS promotion_status,p.error AS promotion_error,p.slack_ts AS promotion_ts,"
    "m.status AS memory_post_status,m.error AS memory_post_error,m.slack_ts AS memory_post_ts "
    "FROM ideas LEFT JOIN capture_receipts c ON c.idea_id=ideas.id "
    "LEFT JOIN promotion_receipts p ON p.idea_id=ideas.id "
    "LEFT JOIN memory_posts m ON m.idea_id=ideas.id"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryInbox:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a"):
            pass
        self.path.chmod(0o600)
        connection = sqlite3.connect(self.path, timeout=1)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                connection.execute("""CREATE TABLE IF NOT EXISTS ideas (
                    id TEXT PRIMARY KEY, source_key TEXT UNIQUE NOT NULL,
                    text TEXT NOT NULL, source TEXT NOT NULL, project TEXT NOT NULL,
                    workspace_id TEXT NOT NULL, channel_id TEXT NOT NULL,
                    author_id TEXT NOT NULL, created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'unreviewed'
                )""")
                for table in RECEIPT_TABLES.values():
                    connection.execute(f"CREATE TABLE IF NOT EXISTS {table} {RECEIPT_COLUMNS}")
                connection.execute(f"CREATE TABLE IF NOT EXISTS memory_posts {MEMORY_POST_COLUMNS}")
                connection.execute(
                    f"CREATE TABLE IF NOT EXISTS capture_files {CAPTURE_FILE_COLUMNS}"
                )
                columns = {row["name"] for row in connection.execute("PRAGMA table_info(ideas)")}
                for column in IDEA_REVIEW_COLUMNS:
                    if column not in columns:
                        connection.execute(
                            f"ALTER TABLE ideas ADD COLUMN {column} TEXT NOT NULL DEFAULT ''"
                        )
                for column, definition in IDEA_POST_COLUMNS.items():
                    if column not in columns:
                        connection.execute(f"ALTER TABLE ideas ADD COLUMN {column} {definition}")
                yield connection
        finally:
            connection.close()

    def capture(
        self,
        *,
        text: str,
        source_key: str,
        source: str,
        project: str,
        workspace_id: str = "",
        channel_id: str = "",
        author_id: str = "",
        receipt_thread_ts: str = "",
        files: list[dict] | None = None,
    ) -> dict:
        if not text.strip() or len(text) > IDEA_TEXT_LIMIT:
            raise ValueError("idea_requires_1_to_8000_characters")
        with self.connect() as db:
            db.execute(
                """INSERT INTO ideas (id,source_key,text,source,project,workspace_id,
                channel_id,author_id,created_at,attention_lane) VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(source_key) DO NOTHING""",
                (
                    uuid.uuid4().hex,
                    source_key,
                    text,
                    source,
                    project,
                    workspace_id,
                    channel_id,
                    author_id,
                    _now(),
                    new_idea_lane(source, author_id, workspace_id, text=text),
                ),
            )
            idea = dict(
                db.execute("SELECT * FROM ideas WHERE source_key=?", (source_key,)).fetchone()
            )
            if receipt_thread_ts:
                db.execute(
                    "INSERT INTO capture_receipts (idea_id,thread_ts) VALUES (?,?) "
                    "ON CONFLICT(idea_id) DO NOTHING",
                    (idea["id"], receipt_thread_ts),
                )
            for file in files or []:
                self._insert_file(db, idea["id"], file)
            idea["files"] = self._files(db, idea["id"])
            return idea

    # ─── Attached files ──────────────────────────────────────

    @staticmethod
    def _insert_file(db, idea_id: str, file: dict) -> None:
        db.execute(
            "INSERT INTO capture_files (file_id,idea_id,name,mimetype,size,url) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(file_id) DO NOTHING",
            (
                file["id"],
                idea_id,
                str(file.get("name") or file["id"])[:200],
                str(file.get("mimetype") or "")[:100],
                int(file.get("size") or 0),
                str(file.get("url") or ""),
            ),
        )

    @staticmethod
    def _files(db, idea_id: str) -> list[dict]:
        # B608 nosec: the only joined text is the literal FILE_PUBLIC_COLUMNS tuple.
        rows = db.execute(
            "SELECT " + ",".join(FILE_PUBLIC_COLUMNS) + " FROM capture_files WHERE idea_id=? "  # nosec B608
            "ORDER BY rowid",
            (idea_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def _with_files(self, db, ideas: list[dict]) -> list[dict]:
        if not ideas:
            return ideas
        by_idea: dict[str, list[dict]] = {}
        marks = ",".join("?" for _ in ideas)
        rows = db.execute(
            "SELECT idea_id," + ",".join(FILE_PUBLIC_COLUMNS) + " FROM capture_files "  # nosec B608
            f"WHERE idea_id IN ({marks}) ORDER BY rowid",
            [idea["id"] for idea in ideas],
        ).fetchall()
        for row in rows:
            item = dict(row)
            by_idea.setdefault(item.pop("idea_id"), []).append(item)
        for idea in ideas:
            idea["files"] = by_idea.get(idea["id"], [])
        return ideas

    def attach_file(self, idea_id: str, file: dict) -> dict:
        """Add a file to an existing capture (backfill for mentions captured before files were read)."""
        with self.connect() as db:
            if db.execute("SELECT 1 FROM ideas WHERE id=?", (idea_id,)).fetchone() is None:
                raise ValueError("idea_not_found")
            self._insert_file(db, idea_id, file)
            return dict(
                db.execute("SELECT * FROM capture_files WHERE file_id=?", (file["id"],)).fetchone()
            )

    def claim_file(self):
        """Lease the oldest due file fetch."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT f.*,i.workspace_id,i.channel_id FROM capture_files f "
                "JOIN ideas i ON i.id=f.idea_id "
                "WHERE f.status IN ('pending','fetching') AND f.next_attempt<=? "
                "ORDER BY f.next_attempt,f.rowid LIMIT 1",
                (time.time(),),
            ).fetchone()
            if row is None:
                return None
            file = dict(row)
            file["lease"] = uuid.uuid4().hex
            file["attempts"] += 1
            db.execute(
                "UPDATE capture_files SET status='fetching',attempts=?,lease=?,next_attempt=? "
                "WHERE file_id=?",
                (file["attempts"], file["lease"], time.time() + 120, file["file_id"]),
            )
            return file

    def finish_file(self, file, *, status, error="", path="", chars=0, delay=0, excerpt=""):
        """Close a fetch attempt. A done fetch appends the excerpt to the idea text once.

        The excerpt makes the capture readable in the inbox and promotable as a
        fact; the full text stays in the saved file for indexing. The file is
        marked done only after that excerpt (or an explicit truncation note) is
        stored, so a later attachment is never reported as read while omitted.
        """
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute(
                "SELECT 1 FROM capture_files WHERE file_id=? AND lease=? AND status='fetching'",
                (file["file_id"], file["lease"]),
            ).fetchone()
            if current is None:
                return
            stamp = time.time() + delay
            if status != "done" or not excerpt:
                db.execute(
                    "UPDATE capture_files SET status=?,error=?,path=?,chars=?,next_attempt=? "
                    "WHERE file_id=? AND lease=? AND status='fetching'",
                    (status, error, path, chars, stamp, file["file_id"], file["lease"]),
                )
                return
            row = db.execute("SELECT text FROM ideas WHERE id=?", (file["idea_id"],)).fetchone()
            if row is None or not self._append_file_excerpt(db, file, row["text"], excerpt):
                db.execute(
                    "UPDATE capture_files SET status='failed',error=?,path=?,chars=?,next_attempt=? "
                    "WHERE file_id=? AND lease=? AND status='fetching'",
                    (
                        "idea_not_found" if row is None else "excerpt_does_not_fit",
                        path,
                        chars,
                        stamp,
                        file["file_id"],
                        file["lease"],
                    ),
                )
                return
            db.execute(
                "UPDATE capture_files SET status='done',error='',path=?,chars=?,next_attempt=? "
                "WHERE file_id=? AND lease=? AND status='fetching'",
                (path, chars, stamp, file["file_id"], file["lease"]),
            )

    def _append_file_excerpt(self, db, file, text: str, excerpt: str) -> bool:
        """Append this file's excerpt under a fair per-file share of the idea budget.

        Remaining unused files (including this one) split whatever room is left
        so the first attachment cannot spend the whole 8k cap. Returns whether
        any excerpt or truncation note was stored.
        """
        marker = f"\n\n[file: {file['name']}]\n"
        if self._file_excerpt_present(text, file["name"]):
            return True
        names = [
            row["name"]
            for row in db.execute(
                "SELECT name FROM capture_files WHERE idea_id=? ORDER BY rowid",
                (file["idea_id"],),
            )
        ]
        remaining = sum(1 for name in names if not self._file_excerpt_present(text, name))
        remaining = max(remaining, 1)
        room = IDEA_TEXT_LIMIT - len(text) - len(marker)

        def store(addition: str) -> bool:
            if len(text) + len(addition) > IDEA_TEXT_LIMIT:
                return False
            db.execute(
                "UPDATE ideas SET text=? WHERE id=?",
                (text + addition, file["idea_id"]),
            )
            return True

        omitted = f"\n\n[file: {file['name']} — {FILE_EXCERPT_OMITTED}]"
        if room <= 0:
            return store(omitted)
        cap = room // remaining
        if cap <= 0:
            return store(omitted)
        note = ""
        body = excerpt
        if len(body) > cap:
            note = FILE_EXCERPT_TRUNCATED
            cut = cap - len(note)
            if cut < 1:
                return store(omitted)
            body = body[:cut].rstrip()
        return store(marker + body + note)

    @staticmethod
    def _file_excerpt_present(text: str, name: str) -> bool:
        return f"\n\n[file: {name}]\n" in text or f"\n\n[file: {name} — " in text

    def file_status(self):
        with self.connect() as db:
            return dict(
                db.execute("SELECT status,count(*) FROM capture_files GROUP BY status").fetchall()
            )

    def retry_file(self, idea_id: str, file_id: str) -> bool:
        with self.connect() as db:
            result = db.execute(
                "UPDATE capture_files SET status='pending',attempts=0,next_attempt=0,error='' "
                "WHERE idea_id=? AND file_id=? AND status='failed'",
                (idea_id, file_id),
            )
            return result.rowcount == 1

    def file_record(self, file_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM capture_files WHERE file_id=?", (file_id,)).fetchone()
            return dict(row) if row else None

    def queue_post(
        self, *, memory_id: str, idea_id: str, channel_id: str, body: str, priority: str = "normal"
    ) -> bool:
        """Queue a Slack post for a local row that is not a promotion (the daily digest).

        Keyed by memory_id like every other post, so one digest per day is posted
        at most once however often the task reruns.
        """
        if priority not in PRIORITIES or not body or not channel_id:
            raise ValueError("invalid_post")
        with self.connect() as db:
            cursor = db.execute(
                "INSERT INTO memory_posts (memory_id,idea_id,channel_id,priority,body) "
                "VALUES (?,?,?,?,?) ON CONFLICT(memory_id) DO NOTHING",
                (memory_id, idea_id, channel_id, priority, body),
            )
            if cursor.rowcount == 1:
                db.execute("UPDATE ideas SET post_requested=1 WHERE id=?", (idea_id,))
            return cursor.rowcount == 1

    def ingest(self, *, text: str, source_key: str, source: str, project: str) -> tuple[dict, bool]:
        """Record a proposal from a local loop, and say whether it is new.

        The source key is the whole deduplication story: a loop that reruns every
        day re-sends the same key for the same finding, the row is left alone, and
        the caller learns it was already there. Nothing here queues a receipt,
        because no unattended loop should cause an outbound message.
        """
        if not text.strip() or len(text) > 8_000:
            raise ValueError("idea_requires_1_to_8000_characters")
        if not source_key.strip() or len(source_key) > 240:
            raise ValueError("idea_requires_a_source_key")
        with self.connect() as db:
            cursor = db.execute(
                """INSERT INTO ideas (id,source_key,text,source,project,workspace_id,
                channel_id,author_id,created_at,attention_lane) VALUES (?,?,?,?,?,'','','',?,?)
                ON CONFLICT(source_key) DO NOTHING""",
                (
                    uuid.uuid4().hex,
                    source_key,
                    text,
                    source,
                    project,
                    _now(),
                    new_idea_lane(source, text=text),
                ),
            )
            created = cursor.rowcount == 1
            idea = dict(
                db.execute(IDEA_SELECT + " WHERE ideas.source_key=?", (source_key,)).fetchone()
            )
            return idea, created

    def get(self, idea_id: str) -> dict | None:
        with self.connect() as db:
            row = db.execute(IDEA_SELECT + " WHERE ideas.id=?", (idea_id,)).fetchone()
            return self._with_files(db, [dict(row)])[0] if row else None

    def promote(
        self,
        idea_id: str,
        *,
        memory_id: str,
        category: str,
        note: str = "",
        priority: str = "normal",
        post_channel_id: str = "",
        post_body: str = "",
    ) -> dict:
        """Mark a capture as logged to Brain memory and queue one fixed Slack receipt.

        The receipt is queued at most once per idea and only when the capture
        arrived through a Slack thread; slash-command captures have no thread.
        A human-approved memory post is queued in the same transaction when a
        body is given, so a promotion and its post commit or roll back together.
        """
        if priority not in PRIORITIES:
            raise ValueError("invalid_priority")
        if not memory_id or len(note) > 2_000 or bool(post_body) != bool(post_channel_id):
            raise ValueError("invalid_promotion")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT i.status,c.thread_ts FROM ideas i "
                "LEFT JOIN capture_receipts c ON c.idea_id=i.id WHERE i.id=?",
                (idea_id,),
            ).fetchone()
            if row is None:
                raise ValueError("idea_not_found")
            if row["status"] == "promoted":
                raise ValueError("idea_already_promoted")
            db.execute(
                "UPDATE ideas SET status='promoted',memory_id=?,memory_category=?,"
                "review_note=?,reviewed_at=?,priority=?,post_requested=? WHERE id=?",
                (
                    memory_id,
                    category,
                    note.strip(),
                    _now(),
                    priority,
                    int(bool(post_body)),
                    idea_id,
                ),
            )
            if post_body:
                # idea_id is unique: a digest row may already have a queued post.
                # Skip rather than raise so the Brain fact and the promotion commit.
                already = db.execute(
                    "SELECT 1 FROM memory_posts WHERE idea_id=? OR memory_id=?",
                    (idea_id, memory_id),
                ).fetchone()
                if already is None:
                    db.execute(
                        "INSERT INTO memory_posts (memory_id,idea_id,channel_id,priority,body) "
                        "VALUES (?,?,?,?,?)",
                        (memory_id, idea_id, post_channel_id, priority, post_body),
                    )
            if row["thread_ts"]:
                db.execute(
                    "INSERT INTO promotion_receipts (idea_id,thread_ts) VALUES (?,?) "
                    "ON CONFLICT(idea_id) DO NOTHING",
                    (idea_id, row["thread_ts"]),
                )
            return dict(db.execute(IDEA_SELECT + " WHERE ideas.id=?", (idea_id,)).fetchone())

    def attach_assignment(
        self, idea_id: str, assignment_id: str, *, replace: bool = False, note: str = ""
    ) -> dict:
        """Claim this capture for one assignment, or release it with an empty id.

        The claim is the thing that keeps a capture from queueing the same work
        twice; it is taken before the assignment record exists so two clicks that
        race cannot both win. `replace` is for a caller that already found the
        recorded assignment gone, and for releasing a claim whose create failed.
        """
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if len(note) > 2_000:
                raise ValueError("invalid_review_note")
            row = db.execute(
                "SELECT status,assignment_id,source,review_outcome FROM ideas WHERE id=?",
                (idea_id,),
            ).fetchone()
            if row is None:
                raise ValueError("idea_not_found")
            if assignment_id and row["status"] == "dismissed":
                raise ValueError("idea_not_assignable")
            if assignment_id and row["assignment_id"] and not replace:
                raise ValueError("idea_already_assigned")
            if assignment_id and row["source"] in LOCAL_PROPOSAL_SOURCES:
                db.execute(
                    "UPDATE ideas SET assignment_id=?,review_outcome='needs_work',"
                    "review_note=?,reviewed_at=? WHERE id=?",
                    (assignment_id, note.strip(), _now(), idea_id),
                )
            elif (
                not assignment_id
                and row["source"] in LOCAL_PROPOSAL_SOURCES
                and row["review_outcome"] == "needs_work"
            ):
                db.execute(
                    "UPDATE ideas SET assignment_id='',review_outcome='',review_note='',"
                    "reviewed_at='' WHERE id=?",
                    (idea_id,),
                )
            else:
                db.execute("UPDATE ideas SET assignment_id=? WHERE id=?", (assignment_id, idea_id))
            return dict(db.execute(IDEA_SELECT + " WHERE ideas.id=?", (idea_id,)).fetchone())

    def triage(self, idea_id: str, *, outcome: str, note: str) -> dict:
        if outcome not in REVIEW_OUTCOMES[1:]:
            raise ValueError("invalid_review_outcome")
        if not note.strip() or len(note) > 2_000:
            raise ValueError("review_note_required")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT status,source,assignment_id FROM ideas WHERE id=?", (idea_id,)
            ).fetchone()
            if row is None:
                raise ValueError("idea_not_found")
            if (
                row["source"] not in LOCAL_PROPOSAL_SOURCES
                or row["status"] != "unreviewed"
                or row["assignment_id"]
            ):
                raise ValueError("idea_not_triageable")
            db.execute(
                "UPDATE ideas SET status='dismissed',review_outcome=?,review_note=?,"
                "reviewed_at=? WHERE id=?",
                (outcome, note.strip(), _now(), idea_id),
            )
            return dict(db.execute(IDEA_SELECT + " WHERE ideas.id=?", (idea_id,)).fetchone())

    def dismiss(self, idea_id: str, *, note: str = "") -> dict:
        if len(note) > 2_000:
            raise ValueError("invalid_review_note")
        return self._transition(
            idea_id,
            allowed=("unreviewed",),
            status="dismissed",
            note=note,
            outcome="",
            error="idea_not_dismissable",
        )

    def restore(self, idea_id: str) -> dict:
        return self._transition(
            idea_id,
            allowed=("dismissed",),
            status="unreviewed",
            note="",
            outcome="",
            error="idea_not_restorable",
        )

    def _transition(self, idea_id, *, allowed, status, note, outcome, error) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT status FROM ideas WHERE id=?", (idea_id,)).fetchone()
            if row is None:
                raise ValueError("idea_not_found")
            if row["status"] not in allowed:
                raise ValueError(error)
            db.execute(
                "UPDATE ideas SET status=?,review_note=?,review_outcome=?,reviewed_at=? WHERE id=?",
                (
                    status,
                    note.strip(),
                    outcome,
                    _now() if status != "unreviewed" else "",
                    idea_id,
                ),
            )
            return dict(db.execute(IDEA_SELECT + " WHERE ideas.id=?", (idea_id,)).fetchone())

    def claim_receipt(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT 'capture' AS kind,r.*,i.workspace_id,i.channel_id,i.memory_id "
                "FROM capture_receipts r JOIN ideas i ON i.id=r.idea_id "
                "WHERE r.status IN ('pending','sending') AND r.next_attempt<=? "
                "UNION ALL "
                "SELECT 'promotion' AS kind,r.*,i.workspace_id,i.channel_id,i.memory_id "
                "FROM promotion_receipts r JOIN ideas i ON i.id=r.idea_id "
                "WHERE r.status IN ('pending','sending') AND r.next_attempt<=? "
                "ORDER BY next_attempt,idea_id,kind LIMIT 1",
                (time.time(), time.time()),
            ).fetchone()
            if row is None:
                return None
            receipt = dict(row)
            receipt["lease"] = uuid.uuid4().hex
            receipt["attempts"] += 1
            db.execute(
                f"UPDATE {RECEIPT_TABLES[receipt['kind']]} SET status='sending',attempts=?,"  # nosec B608
                "lease=?,next_attempt=? WHERE idea_id=?",
                (receipt["attempts"], receipt["lease"], time.time() + 120, receipt["idea_id"]),
            )
            return receipt

    def finish_receipt(self, receipt, *, status, error="", slack_ts="", delay=0):
        table = RECEIPT_TABLES[receipt.get("kind", "capture")]
        with self.connect() as db:
            db.execute(
                f"UPDATE {table} SET status=?,error=?,slack_ts=?,next_attempt=? "  # nosec B608
                "WHERE idea_id=? AND lease=? AND status='sending'",
                (
                    status,
                    error,
                    slack_ts,
                    time.time() + delay,
                    receipt["idea_id"],
                    receipt["lease"],
                ),
            )

    def receipt_status(self, kind: str = "capture"):
        table = RECEIPT_TABLES[kind]
        with self.connect() as db:
            return dict(
                db.execute(
                    f"SELECT status,count(*) FROM {table} GROUP BY status"  # nosec B608
                ).fetchall()
            )

    def retry_receipt(self, idea_id, kind: str = "capture"):
        table = RECEIPT_TABLES[kind]
        with self.connect() as db:
            result = db.execute(
                f"UPDATE {table} SET status='pending',attempts=0,next_attempt=0,"  # nosec B608
                "error='' WHERE idea_id=? AND status='failed'",
                (idea_id,),
            )
            return result.rowcount == 1

    def claim_memory_post(self):
        """Lease the most urgent due post; priority decides before age."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT m.*,i.workspace_id FROM memory_posts m JOIN ideas i ON i.id=m.idea_id "  # nosec B608
                "WHERE m.status IN ('pending','sending') AND m.next_attempt<=? "
                "ORDER BY " + PRIORITY_RANK.format("m.priority") + ",m.next_attempt,m.memory_id "
                "LIMIT 1",
                (time.time(),),
            ).fetchone()
            if row is None:
                return None
            post = dict(row)
            post["lease"] = uuid.uuid4().hex
            post["attempts"] += 1
            db.execute(
                "UPDATE memory_posts SET status='sending',attempts=?,lease=?,next_attempt=? "
                "WHERE memory_id=?",
                (post["attempts"], post["lease"], time.time() + 120, post["memory_id"]),
            )
            return post

    def finish_memory_post(self, post, *, status, error="", slack_ts="", delay=0):
        with self.connect() as db:
            db.execute(
                "UPDATE memory_posts SET status=?,error=?,slack_ts=?,next_attempt=? "
                "WHERE memory_id=? AND lease=? AND status='sending'",
                (status, error, slack_ts, time.time() + delay, post["memory_id"], post["lease"]),
            )

    def memory_post_status(self):
        with self.connect() as db:
            return dict(
                db.execute("SELECT status,count(*) FROM memory_posts GROUP BY status").fetchall()
            )

    def retry_memory_post(self, idea_id):
        with self.connect() as db:
            result = db.execute(
                "UPDATE memory_posts SET status='pending',attempts=0,next_attempt=0,error='' "
                "WHERE idea_id=? AND status='failed'",
                (idea_id,),
            )
            return result.rowcount == 1

    def review_health(self, *, days: int, project: str = "") -> dict:
        """Counts of local proposals by source, project and review outcome.

        Reads the persisted outcome column; it never parses proposal text. The
        window is bounded and expressed in UTC, because these rows are written by
        loops on a UTC schedule and a local-time window would cut a day in half.
        """
        if days < 1 or days > MAX_REVIEW_WINDOW_DAYS:
            raise ValueError("invalid_review_window")
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        clauses = [PROPOSAL_SOURCE_SQL, "ideas.created_at>=?"]
        args: list = [*LOCAL_PROPOSAL_SOURCES, since]
        if project:
            clauses.append("ideas.project=?")
            args.append(project)
        where = " WHERE " + " AND ".join(clauses)
        empty = {bucket: 0 for bucket in REVIEW_BUCKETS}
        totals = dict(empty)
        by_source: dict[str, dict] = {}
        by_project: dict[str, dict] = {}
        with self.connect() as db:
            rows = db.execute(
                "SELECT ideas.source,ideas.project,"  # nosec B608
                + REVIEW_BUCKET_SQL
                + " AS bucket,count(*) FROM ideas"
                + where
                + " GROUP BY ideas.source,ideas.project,bucket",
                args,
            ).fetchall()
        for source, project_name, bucket, count in rows:
            if bucket not in totals:  # an outcome this version does not know
                bucket = UNCLASSIFIED
            totals[bucket] += count
            by_source.setdefault(source, {"source": source, **empty})[bucket] += count
            group = by_project.setdefault(
                project_name or "unassigned", {"project": project_name or "unassigned", **empty}
            )
            group[bucket] += count
        filed = sum(totals.values())
        reviewed = filed - totals["open"]
        return {
            "window_days": days,
            "since": since,
            "filed": filed,
            "reviewed": reviewed,
            "totals": totals,
            "by_source": sorted(
                by_source.values(),
                key=lambda row: -sum(value for key, value in row.items() if key != "source"),
            ),
            "by_project": sorted(
                by_project.values(),
                key=lambda row: -sum(value for key, value in row.items() if key != "project"),
            ),
        }

    def list(
        self,
        *,
        idea_id: str = "",
        project: str = "",
        source: str = "",
        query: str = "",
        offset: int = 0,
        status: str = "",
        outcome: str = "",
        priority: str = "",
        sort: str = "newest",
        attention: str = "",
    ) -> dict:
        if status and status not in IDEA_STATUSES:
            raise ValueError("invalid_idea_status")
        if outcome and outcome not in (*REVIEW_OUTCOMES, UNCLASSIFIED, "open"):
            raise ValueError("invalid_review_outcome")
        if (priority and priority not in PRIORITIES) or sort not in IDEA_SORTS:
            raise ValueError("invalid_idea_query")
        if attention and attention not in ATTENTION_LANES:
            raise ValueError("invalid_attention_lane")
        clauses, args = [], []
        if idea_id:
            clauses.append("ideas.id=?")
            args.append(idea_id)
        if attention:
            clauses.append("(" + ATTENTION_SQL + ")=?")
            args.append(attention)
        if project:
            clauses.append("ideas.project=?")
            args.append(project)
        if source == LOCAL_PROPOSALS_FILTER:
            clauses.append(PROPOSAL_SOURCE_SQL)
            args.extend(LOCAL_PROPOSAL_SOURCES)
        elif source:
            clauses.append("ideas.source=?")
            args.append(source)
        if query:
            clauses.append("instr(lower(ideas.text), lower(?)) > 0")
            args.append(query)
        if outcome == "open":
            clauses.append("ideas.status='unreviewed' AND ideas.assignment_id=''")
            clauses.append("ideas.review_outcome=''")
        elif outcome == UNCLASSIFIED:
            clauses.append("ideas.review_outcome=''")
            clauses.append("NOT (ideas.status='unreviewed' AND ideas.assignment_id='')")
        elif outcome:
            clauses.append("ideas.review_outcome=?")
            args.append(outcome)
        if priority:
            clauses.append("ideas.priority=?")
            args.append(priority)
        scope = " WHERE " + " AND ".join(clauses) if clauses else ""
        if status:
            clauses.append("ideas.status=?")
            args.append(status)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.connect() as db:
            total = db.execute("SELECT count(*) FROM ideas" + where, args).fetchone()[0]  # nosec B608
            counts = {name: 0 for name in IDEA_STATUSES}
            counts.update(
                db.execute(
                    "SELECT ideas.status,count(*) FROM ideas"  # nosec B608
                    + scope
                    + " GROUP BY ideas.status",
                    args[: len(args) - (1 if status else 0)],
                ).fetchall()
            )
            order = PRIORITY_RANK.format("ideas.priority") + "," if sort == "priority" else ""
            rows = db.execute(
                IDEA_SELECT
                + where
                + " ORDER BY "
                + order
                + "ideas.created_at DESC,ideas.id DESC LIMIT 50 OFFSET ?",
                [*args, offset],
            )
            return {
                "ideas": self._with_files(db, [dict(row) for row in rows]),
                "total": total,
                "offset": offset,
                "counts": counts,
                "attention_counts": dict(
                    db.execute(
                        # Fixed internal CASE expression; no request values.
                        "SELECT " + ATTENTION_SQL + ",count(*) FROM ideas "  # nosec B608
                        "WHERE status='unreviewed' GROUP BY 1"
                    ).fetchall()
                ),
            }

    def attention_preview(self, offset=0):
        with self.connect() as db:
            rows = [
                dict(row)
                for row in db.execute(
                    "SELECT * FROM ideas WHERE status='unreviewed' ORDER BY created_at DESC,id DESC"
                )
            ]
        counts = {lane: 0 for lane in (*ATTENTION_LANES, "linked_work")}
        preview = []
        for row in rows:
            lane, reason = classify_idea(row)
            counts[lane] += 1
            preview.append({**row, "proposed_lane": lane, "reason": reason})
        return {
            "total": len(rows),
            "offset": offset,
            "counts": counts,
            "ideas": preview[offset : offset + 50],
            "preview_only": True,
        }
