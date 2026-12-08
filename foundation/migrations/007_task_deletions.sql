-- A record of every task deleted from the platform: what it was and who removed it (the task's own rows go with it).
-- Rebuilt on 2026-12-03 from the database, where an earlier copy of the platform had already created it (that copy's
-- code was lost); IF NOT EXISTS, so it changes nothing where the table is there already.
CREATE TABLE IF NOT EXISTS task_deletions (
    id            bigserial PRIMARY KEY,
    task_id       text NOT NULL,
    workflow_type text NOT NULL,
    status        text NOT NULL,
    outcome       text,
    created_by    text NOT NULL DEFAULT '',
    deleted_by    text NOT NULL DEFAULT '',
    files_removed integer NOT NULL DEFAULT 0,
    deleted_at    timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS task_deletions_by_time ON task_deletions (deleted_at DESC);
