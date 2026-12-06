-- ECOVIA AI persistent memory (SQLite)

CREATE TABLE IF NOT EXISTS classifications (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at          TEXT    NOT NULL,              -- ISO-8601 local time with offset
    description         TEXT    NOT NULL,              -- what the user typed
    cleaned_text        TEXT    NOT NULL,              -- output of the perception module
    predicted_category  TEXT,                          -- raw top class from the ML model
    final_category      TEXT,                          -- category after reasoning (NULL = unresolved)
    confidence          REAL,                          -- probability of the top class (0-1)
    decision_status     TEXT    NOT NULL,              -- confident | uncertain | clarify | hazard | invalid
    hazard_level        TEXT    NOT NULL DEFAULT 'none', -- none | info | warning | critical
    safety_flags        TEXT    NOT NULL DEFAULT '[]', -- JSON list of triggered safety rule ids
    recyclable          INTEGER,                       -- 1 yes, 0 no, NULL depends / unknown
    disposal_action     TEXT,                          -- recommended disposal method
    explanation         TEXT,                          -- human-readable explanation
    activity_log        TEXT    NOT NULL DEFAULT '[]', -- JSON agent trace
    feedback            TEXT,                          -- correct | incorrect | NULL
    corrected_category  TEXT,                          -- user's correction, if any
    feedback_note       TEXT,
    feedback_at         TEXT
);

CREATE INDEX IF NOT EXISTS idx_classifications_created ON classifications (created_at);
CREATE INDEX IF NOT EXISTS idx_classifications_category ON classifications (final_category);
CREATE INDEX IF NOT EXISTS idx_classifications_cleaned ON classifications (cleaned_text);
