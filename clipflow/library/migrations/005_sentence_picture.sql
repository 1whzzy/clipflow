-- Migration 005: what the viewer sees while each sentence is said. A sentence is kept for what the
-- anchor says either way; the picture only decides how it can be used: `good` on screen as it is,
-- `ok` on screen with care (the product is only partly in view), `bad` as voice only (the product isn't
-- in view: the anchor eating, someone else talking off screen …), `unknown` when frames couldn't be judged.
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS picture text NOT NULL DEFAULT 'unknown'
    CHECK (picture IN ('good', 'ok', 'bad', 'unknown'));
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS picture_note text NOT NULL DEFAULT '';
ALTER TABLE sentences ADD COLUMN IF NOT EXISTS picture_frame text;   -- a frame from the sentence (JPEG path)
