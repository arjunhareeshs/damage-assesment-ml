-- HASTE × DamageTriageFormer: complete PostGIS schema (EPSG:4326).
--
-- The only SQL file. docker-compose mounts it into the postgis container's
-- /docker-entrypoint-initdb.d/, which runs it once, on the first start with
-- an empty volume. Every statement is idempotent, so it can also be applied
-- by hand to an existing database:
--   docker exec -i haste-postgis-1 psql -U haste -d haste < db/schema.sql
-- Table and column reference: db/SCHEMA.md

CREATE EXTENSION IF NOT EXISTS postgis;

-- ---------------------------------------------------------------------------
-- hg_buildings: building footprints per image layer, plus the latest
-- published damage result of each building (the map's "current" layer).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hg_buildings (
    building_id         TEXT NOT NULL,
    image_layer_id      TEXT NOT NULL,
    project_id          TEXT NOT NULL,
    geometry            GEOMETRY(Geometry, 4326) NOT NULL,
    subtype             TEXT,
    class               TEXT,
    attributes          JSONB,
    footprint_source    TEXT,
    footprint_version   TEXT,
    damage_class        INTEGER,
    damage_class_name   TEXT,
    confidence          DOUBLE PRECISION,
    result_status       TEXT,
    review_status       TEXT NOT NULL DEFAULT 'unclassified',
    last_assessment_id  TEXT,
    imagery_updated_at  TIMESTAMPTZ,
    updated_at          TIMESTAMPTZ,
    PRIMARY KEY (image_layer_id, building_id)
);
CREATE INDEX IF NOT EXISTS hg_buildings_geom_gix
    ON hg_buildings USING GIST (geometry);
CREATE INDEX IF NOT EXISTS hg_buildings_damaged_gix
    ON hg_buildings USING GIST (geometry) WHERE damage_class IS NOT NULL;
CREATE INDEX IF NOT EXISTS hg_buildings_image_layer_id_idx
    ON hg_buildings (image_layer_id);

-- ---------------------------------------------------------------------------
-- hg_imagery: catalogue of the individual post-event TIFs of a layer.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hg_imagery (
    imagery_id      TEXT PRIMARY KEY,
    project_id      TEXT NOT NULL,
    image_layer_id  TEXT NOT NULL,
    file_uri        TEXT NOT NULL,
    footprint       GEOMETRY(Geometry, 4326) NOT NULL,
    crs             TEXT NOT NULL,
    transform       DOUBLE PRECISION[],
    width           INTEGER NOT NULL,
    height          INTEGER NOT NULL,
    pixel_size_x    DOUBLE PRECISION NOT NULL,
    pixel_size_y    DOUBLE PRECISION NOT NULL,
    band_count      INTEGER NOT NULL,
    dtype           TEXT NOT NULL,
    nodata          DOUBLE PRECISION,
    event_id        TEXT,
    role            TEXT NOT NULL DEFAULT 'post',
    source_version  TEXT DEFAULT '1.0',
    active          BOOLEAN NOT NULL DEFAULT TRUE,
    retired_at      TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_hg_imagery_layer_file UNIQUE (image_layer_id, file_uri)
);
CREATE INDEX IF NOT EXISTS hg_imagery_footprint_gix
    ON hg_imagery USING GIST (footprint);
CREATE INDEX IF NOT EXISTS hg_imagery_image_layer_id_idx
    ON hg_imagery (image_layer_id);
CREATE INDEX IF NOT EXISTS hg_imagery_active_idx
    ON hg_imagery (image_layer_id) WHERE active;

-- ---------------------------------------------------------------------------
-- hg_assessments: one row per damage-triage run (the drawn AOI + progress).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hg_assessments (
    assessment_id          TEXT PRIMARY KEY,
    project_id             TEXT NOT NULL,
    image_layer_id         TEXT NOT NULL,
    event_id               TEXT,
    name                   TEXT,
    aoi_geometry           GEOMETRY(Geometry, 4326) NOT NULL,
    aoi_area_km2           DOUBLE PRECISION NOT NULL,
    inclusion_policy       TEXT NOT NULL DEFAULT 'intersects_aoi',
    status                 TEXT NOT NULL DEFAULT 'submitted',
    config                 JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_repo             TEXT,
    model_digest           TEXT,
    preprocessing_version  TEXT DEFAULT '1.0.0',
    eligible_buildings     INTEGER,
    total_units            INTEGER,
    completed_units        INTEGER NOT NULL DEFAULT 0,
    failed_units           INTEGER NOT NULL DEFAULT 0,
    submitted_by           TEXT,
    error                  TEXT,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at           TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS hg_assessments_aoi_gix
    ON hg_assessments USING GIST (aoi_geometry);
CREATE INDEX IF NOT EXISTS hg_assessments_project_layer_idx
    ON hg_assessments (project_id, image_layer_id);

-- ---------------------------------------------------------------------------
-- Run plumbing: GPU batches, 1024x1024 tile windows, window->building links
-- and raw per-window predictions. Written and read only by the pipeline.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hg_batches (
    batch_id          TEXT PRIMARY KEY,
    assessment_id     TEXT NOT NULL REFERENCES hg_assessments (assessment_id) ON DELETE CASCADE,
    status            TEXT NOT NULL DEFAULT 'pending',
    attempts          INTEGER NOT NULL DEFAULT 0,
    runner_job_id     TEXT,
    runner_task_id    TEXT,
    lease_expires_at  TIMESTAMPTZ,
    error             TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS hg_batches_assessment_status_idx
    ON hg_batches (assessment_id, status);

CREATE TABLE IF NOT EXISTS hg_processing_units (
    unit_id               TEXT PRIMARY KEY,
    assessment_id         TEXT NOT NULL REFERENCES hg_assessments (assessment_id) ON DELETE CASCADE,
    imagery_id            TEXT NOT NULL REFERENCES hg_imagery (imagery_id) ON DELETE CASCADE,
    batch_id              TEXT REFERENCES hg_batches (batch_id) ON DELETE SET NULL,
    col_off               INTEGER NOT NULL,
    row_off               INTEGER NOT NULL,
    width                 INTEGER NOT NULL,
    height                INTEGER NOT NULL,
    bounds                GEOMETRY(Polygon, 4326) NOT NULL,
    kind                  TEXT NOT NULL DEFAULT 'grid',
    status                TEXT NOT NULL DEFAULT 'pending',
    attempts              INTEGER NOT NULL DEFAULT 0,
    valid_pixel_fraction  DOUBLE PRECISION,
    error                 TEXT
);
CREATE INDEX IF NOT EXISTS hg_processing_units_bounds_gix
    ON hg_processing_units USING GIST (bounds);
CREATE INDEX IF NOT EXISTS hg_processing_units_assessment_idx
    ON hg_processing_units (assessment_id, status);
CREATE INDEX IF NOT EXISTS hg_processing_units_batch_idx
    ON hg_processing_units (batch_id);

CREATE TABLE IF NOT EXISTS hg_unit_buildings (
    unit_id            TEXT NOT NULL REFERENCES hg_processing_units (unit_id) ON DELETE CASCADE,
    building_id        TEXT NOT NULL,
    coverage_fraction  DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (unit_id, building_id)
);
CREATE INDEX IF NOT EXISTS hg_unit_buildings_building_idx
    ON hg_unit_buildings (building_id);

CREATE TABLE IF NOT EXISTS hg_prediction_evidence (
    assessment_id         TEXT NOT NULL REFERENCES hg_assessments (assessment_id) ON DELETE CASCADE,
    building_id           TEXT NOT NULL,
    unit_id               TEXT NOT NULL REFERENCES hg_processing_units (unit_id) ON DELETE CASCADE,
    probs                 DOUBLE PRECISION[] NOT NULL,
    class                 INTEGER NOT NULL,
    confidence            DOUBLE PRECISION NOT NULL,
    coverage_fraction     DOUBLE PRECISION NOT NULL,
    valid_pixel_fraction  DOUBLE PRECISION,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (assessment_id, building_id, unit_id)
);
CREATE INDEX IF NOT EXISTS hg_prediction_evidence_assessment_bldg_idx
    ON hg_prediction_evidence (assessment_id, building_id);

-- ---------------------------------------------------------------------------
-- hg_damage_assessments: aggregated result per building per run, with its
-- status and analyst review. Backs review, statistics, map and history.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hg_damage_assessments (
    assessment_id          TEXT NOT NULL REFERENCES hg_assessments (assessment_id) ON DELETE CASCADE,
    building_id            TEXT NOT NULL,
    image_layer_id         TEXT NOT NULL,
    damage_class           INTEGER,
    damage_class_name      TEXT,
    confidence             DOUBLE PRECISION,
    damage_percentage      DOUBLE PRECISION,
    result_status          TEXT NOT NULL DEFAULT 'completed',
    boundary_intersecting  BOOLEAN NOT NULL DEFAULT FALSE,
    aoi_overlap_fraction   DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    winning_unit_id        TEXT,
    model_digest           TEXT,
    preprocessing_version  TEXT,
    footprint_version      TEXT,
    review_status          TEXT NOT NULL DEFAULT 'pending_review',
    reviewed_by            TEXT,
    reviewed_at            TIMESTAMPTZ,
    created_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (assessment_id, building_id)
);
CREATE INDEX IF NOT EXISTS hg_damage_assessments_layer_bldg_idx
    ON hg_damage_assessments (image_layer_id, building_id);
CREATE INDEX IF NOT EXISTS hg_damage_assessments_status_idx
    ON hg_damage_assessments (assessment_id, result_status);
CREATE INDEX IF NOT EXISTS hg_damage_assessments_review_idx
    ON hg_damage_assessments (assessment_id, review_status);

-- ---------------------------------------------------------------------------
-- hg_damage_results: THE OUTPUT. One row per scored building per run,
-- written automatically when a run finishes aggregating. geometry is the
-- building footprint as a GeoJSON geometry object, exactly as in GeoJSON.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS hg_damage_results (
    assessment_id      TEXT NOT NULL REFERENCES hg_assessments (assessment_id) ON DELETE CASCADE,
    building_id        TEXT NOT NULL,
    image_layer_id     TEXT NOT NULL,
    damage_class       SMALLINT NOT NULL CHECK (damage_class BETWEEN 0 AND 4),
    damage_class_name  TEXT NOT NULL,
    confidence         DOUBLE PRECISION NOT NULL,
    geometry           JSONB NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (assessment_id, building_id)
);
CREATE INDEX IF NOT EXISTS hg_damage_results_layer_bldg_idx
    ON hg_damage_results (image_layer_id, building_id);
