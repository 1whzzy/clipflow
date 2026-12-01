-- Migration 007: a filed file that is no longer on disk (moved, renamed, deleted) is `missing`: reads that
-- serve clip runs only use `processed` files, so a missing one is skipped instead of failing a render.
-- The watcher (workflows/watch.py) sets it, and puts it back to `processed` when the file reappears.
ALTER TABLE assets DROP CONSTRAINT IF EXISTS assets_status_check;
ALTER TABLE assets ADD CONSTRAINT assets_status_check CHECK (status IN ('pending', 'processed', 'rejected', 'missing'));
