-- Migration 006: each sentence judged twice, separately, for retrieval and generation (2026-11-28).
--   voice:   can the anchor's words be used on their own? good / usable (with care) / poor, and why
--   picture: can what is on screen while they are said be shown? (picture, from 005) and why not
--   usage:   what generation may do with the sentence: as_is (her words over her picture),
--            voice_only (her words over other footage), skip (don't use)
-- All computed locally (rules from config.yaml, the audio, OpenCV); `assessed` is the version of the
-- rules that produced them, so a backfill knows what to redo.
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS voice text NOT NULL DEFAULT 'unknown'
    CHECK (voice IN ('good', 'usable', 'poor', 'unknown'));
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS voice_issues jsonb NOT NULL DEFAULT '[]';
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS picture_issues jsonb NOT NULL DEFAULT '[]';
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS usage text NOT NULL DEFAULT 'unknown'
    CHECK (usage IN ('as_is', 'voice_only', 'skip', 'unknown'));
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS speech_rate real;   -- characters per second of speech
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS loudness_db real;   -- RMS level of the sentence, dBFS
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS away_ms int;        -- time with nobody in the picture (OpenCV)
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS assessed int NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS sentences_by_usage ON sentences (product, usage);
