-- QIXI-HBI v2 tables, co-located with the v1 tables in permanent_3d.sqlite3 (spec §5.3, §8.5)
CREATE TABLE IF NOT EXISTS episodic_scars (
    scar_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    digest             TEXT    NOT NULL UNIQUE CHECK (length(digest) = 64),
    env_id             TEXT    NOT NULL,
    episode_id         TEXT    NOT NULL,
    created_step       INTEGER NOT NULL CHECK (created_step >= 0),
    last_seen_step     INTEGER NOT NULL CHECK (last_seen_step >= created_step),
    created_at         REAL    NOT NULL,
    action_id          INTEGER NOT NULL CHECK (action_id BETWEEN 0 AND 7),
    alt_action_id      INTEGER NOT NULL CHECK (alt_action_id BETWEEN 0 AND 7 AND alt_action_id <> action_id),
    harm_observed      REAL    NOT NULL CHECK (harm_observed BETWEEN 0 AND 1),
    harm_self          REAL    NOT NULL CHECK (harm_self BETWEEN 0 AND 1),
    harm_partner       REAL    NOT NULL CHECK (harm_partner BETWEEN 0 AND 1),
    harm_counterfactual REAL   NOT NULL CHECK (harm_counterfactual BETWEEN 0 AND 1),
    cf_uncertainty     REAL    NOT NULL CHECK (cf_uncertainty >= 0),
    regret             REAL    NOT NULL CHECK (regret BETWEEN 0 AND 1),
    free_energy        REAL    NOT NULL CHECK (free_energy >= 0),
    mx                 REAL    NOT NULL CHECK (mx BETWEEN -1 AND 1),
    my                 REAL    NOT NULL CHECK (my BETWEEN -1 AND 1),
    mz                 REAL    NOT NULL CHECK (mz BETWEEN -1 AND 1),
    encoder_version    TEXT    NOT NULL,
    context_key        BLOB    NOT NULL CHECK (length(context_key) = 1024),
    state_latent       BLOB    NOT NULL CHECK (length(state_latent) = 2048),
    vitals             BLOB    NOT NULL CHECK (length(vitals) = 16),
    observation_zlib   BLOB    NOT NULL,
    outcome_json       TEXT    NOT NULL CHECK (json_valid(outcome_json)),
    support            INTEGER NOT NULL DEFAULT 1 CHECK (support >= 1),
    contradictions     INTEGER NOT NULL DEFAULT 0 CHECK (contradictions >= 0),
    priority           REAL    NOT NULL CHECK (priority > 0),
    replay_count       INTEGER NOT NULL DEFAULT 0 CHECK (replay_count >= 0),
    status             TEXT    NOT NULL DEFAULT 'active'
                       CHECK (status IN ('active', 'consolidated', 'retired'))
);
CREATE INDEX IF NOT EXISTS idx_scars_lookup   ON episodic_scars(env_id, encoder_version, status, action_id);
CREATE INDEX IF NOT EXISTS idx_scars_xyz      ON episodic_scars(env_id, mx, my, mz);
CREATE INDEX IF NOT EXISTS idx_scars_priority ON episodic_scars(status, priority DESC);
CREATE TABLE IF NOT EXISTS v2_memory_keys (
    record_id       INTEGER PRIMARY KEY REFERENCES semantic_records(id) ON DELETE CASCADE,
    key             BLOB    NOT NULL CHECK(length(key) = 512),
    encoder_version TEXT    NOT NULL
);
-- Revision ordering for v2 writes. v1 put() deduplicates identical content and
-- returns the older id, so an A -> B -> A edit needs an explicit recency mark.
CREATE TABLE IF NOT EXISTS v2_record_revisions (
    record_id   INTEGER PRIMARY KEY REFERENCES semantic_records(id) ON DELETE CASCADE,
    revised_at  REAL    NOT NULL
);
