-- Migration 004: the knowledge base (RAG). Two kinds of documents, both searchable by meaning (a
-- multilingual-e5-large vector, 1024 dims, computed on this machine's GPU) and by wording (trigrams):
--   sentences  what anchors said about a product in our replays (migration 003), now with a vector
--   cases      the team's reference libraries: 爆款拆解素材库 and 优秀切片文案库, one row per top video
-- pgvector lives in `public` (the image pgvector/pgvector:*-pg18-trixie); every schema shares it.

CREATE EXTENSION IF NOT EXISTS vector SCHEMA public;
CREATE EXTENSION IF NOT EXISTS pg_trgm SCHEMA public;

ALTER TABLE sentences ADD COLUMN IF NOT EXISTS embedding vector(1024);
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS embedded_by text;     -- the model, so a model change re-embeds
CREATE INDEX IF NOT EXISTS sentences_by_meaning ON sentences USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS sentences_by_wording ON sentences USING gin (text gin_trgm_ops);

CREATE TABLE IF NOT EXISTS cases (
    id            text PRIMARY KEY,                  -- source:row, stable across re-imports
    source        text NOT NULL CHECK (source IN ('breakdown', 'copy_library')),
    product       text NOT NULL DEFAULT '',
    category      text NOT NULL DEFAULT '',          -- the library's own category (裤子, 半身裙 …)
    hook_type     text NOT NULL DEFAULT '',          -- normalized (情绪, 痛点, 卖点（版型） …)
    hook_type_raw text NOT NULL DEFAULT '',
    hook_text     text NOT NULL DEFAULT '',          -- the opening: 钩子文案 / 前五秒文案
    script        text NOT NULL DEFAULT '',          -- the whole script, when recorded
    selling_points jsonb NOT NULL DEFAULT '[]',
    scene         text NOT NULL DEFAULT '',
    pain_point    text NOT NULL DEFAULT '',
    anchor        text NOT NULL DEFAULT '',          -- the IP / account
    gmv           numeric,
    published_at  timestamptz,
    url           text NOT NULL DEFAULT '',
    shots         int,
    body          text NOT NULL,                     -- what is embedded and matched: hook + points + script
    embedding     vector(1024),
    embedded_by   text,
    imported_at   timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS cases_by_category ON cases (category, hook_type);
CREATE INDEX IF NOT EXISTS cases_by_meaning ON cases USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS cases_by_wording ON cases USING gin (body gin_trgm_ops);
