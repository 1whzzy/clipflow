-- Migration 008: how long the anchor pauses before and after each sentence (a voice-activity model, local).
-- Livestream anchors mostly run one sentence into the next: a quote cut out where there is no pause starts
-- or ends mid-sound however carefully it is cut (2026-11-28 review: "the last sound gets cut off").
-- The quote picker prefers sentences with a pause at both ends.
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS pause_before_ms int;
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS pause_after_ms int;
