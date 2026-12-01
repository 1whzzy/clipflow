-- Migration 003: the knowledge base's sentence library. A confirmed selling stretch of a replay, split
-- sentence by sentence; only the sentences where the anchor talks about the product are kept, each
-- with what it talks about. Replaced with its segment (ON DELETE CASCADE) when a file is ingested again.

CREATE TABLE IF NOT EXISTS sentences (
    id            text PRIMARY KEY,
    segment_id    text NOT NULL REFERENCES segments (id) ON DELETE CASCADE,
    asset_id      text NOT NULL REFERENCES assets (id) ON DELETE CASCADE,
    product       text NOT NULL,
    n             int  NOT NULL,                     -- order inside its segment
    start_ms      int  NOT NULL CHECK (start_ms >= 0),
    end_ms        int  NOT NULL,
    text          text NOT NULL,
    topic         text NOT NULL,                     -- 面料 / 版型 / 价格优惠 … (clipflow/agents/sentences.py)
    complete      boolean NOT NULL,                  -- understandable on its own
    words         jsonb,                             -- word timestamps, when the ASR gave them
    task_id       text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT sentence_ordered CHECK (end_ms > start_ms)
);

CREATE INDEX IF NOT EXISTS sentences_by_product ON sentences (product, topic);
CREATE INDEX IF NOT EXISTS sentences_by_segment ON sentences (segment_id, n);

-- How many sentences of the stretch were about something else (NULL = not split yet).
ALTER TABLE segments ADD COLUMN IF NOT EXISTS sentences_skipped int;
