# Database schema

PostgreSQL 16 + PostGIS 3.4. All geometry is EPSG:4326 (lon/lat).

The whole schema is one file, [`schema.sql`](schema.sql). There are no migrations.

- **New database:** `docker-compose.yml` mounts `schema.sql` into the postgis container. It runs automatically the first time the container starts with an empty `postgis-data` volume.
- **Existing database:** the file is only auto-applied to an *empty* volume, so a database created before a table was added (an old local volume, or an Azure database nobody ran the file against) is missing it. Apply the file by hand after every upgrade. Submitting an assessment checks that all pipeline tables exist and returns HTTP 503 naming the missing ones, and a run that starts without them fails at once with the same message. Every statement is `IF NOT EXISTS`, so you can re-apply the file safely. It creates whatever is missing and leaves existing tables and data alone:

  ```bash
  docker exec -i haste-postgis-1 psql -U haste -d haste < db/schema.sql
  ```

To change the schema, edit `schema.sql` and this file together.

---

## Output table: `hg_damage_results`

This table is the result of a damage-triage run. It has one row per building that the model scored, for each run (assessment).

**When it's written.** The pipeline writes it automatically, with no export step. When a run reaches the aggregating step, `AoiAssessmentPostprocessor._handle_aggregating` calls `assessment_store.write_damage_results(assessment_id)`. That function is a single `INSERT … SELECT` from `hg_damage_assessments` joined with `hg_buildings`.

**Which buildings get a row.** Every building that received a damage class. Buildings the model couldn't score have no class, so they get no row. These are buildings on no-data pixels (`insufficient_data`) or buildings whose processing window failed (`failed`).

| Column | Type | Null | Meaning |
|---|---|---|---|
| `assessment_id` | `TEXT` | no | The run. FK to `hg_assessments`. Deleting the run deletes its rows. |
| `building_id` | `TEXT` | no | The building. Same value as the GeoJSON feature `id`. |
| `image_layer_id` | `TEXT` | no | The imagery layer the run was made on. |
| `damage_class` | `SMALLINT` | no | Output class, 0–4 (see the class table below). Enforced by a `CHECK`. |
| `damage_class_name` | `TEXT` | no | Name of the class. |
| `confidence` | `DOUBLE PRECISION` | no | Model probability of `damage_class`, from 0 to 1. |
| `geometry` | `JSONB` | no | The building footprint as a GeoJSON geometry object, such as `{"type": "Polygon", "coordinates": [[[lon, lat], …]]}`. |
| `created_at` | `TIMESTAMPTZ` | no | When the row was first written. |
| `updated_at` | `TIMESTAMPTZ` | no | When the row was last written. It equals `created_at` unless the run was aggregated again. |

- **Primary key:** `(assessment_id, building_id)`
- **Index:** `(image_layer_id, building_id)`, for looking up a building across runs.

### Damage classes

| `damage_class` | `damage_class_name` |
|---|---|
| 0 | Undamaged |
| 1 | Partial Roof Damage |
| 2 | Total Roof Damage |
| 3 | Partial Structural Collapse |
| 4 | Total Structural Collapse |

### Example row

| assessment_id | building_id | image_layer_id | damage_class | damage_class_name | confidence | geometry | created_at | updated_at |
|---|---|---|---|---|---|---|---|---|
| `ast-0ff9a97e-…` | `0084cfdd4de6…` | `3343348f-…` | 0 | Undamaged | 0.981 | `{"type": "Polygon", "coordinates": [[[-98.252501, 30.760497], …]]}` | 2026-12-16 06:00:30+00 | 2026-12-16 06:00:30+00 |

### Queries

All the results of one run:

```sql
SELECT * FROM hg_damage_results WHERE assessment_id = 'ast-…' ORDER BY building_id;
```

Class counts for one run:

```sql
SELECT damage_class, damage_class_name, count(*)
FROM hg_damage_results WHERE assessment_id = 'ast-…'
GROUP BY 1, 2 ORDER BY 1;
```

One run as a GeoJSON FeatureCollection, ready for a map or QGIS:

```sql
SELECT jsonb_build_object(
  'type', 'FeatureCollection',
  'features', jsonb_agg(jsonb_build_object(
    'type', 'Feature',
    'id', building_id,
    'geometry', geometry,
    'properties', jsonb_build_object(
      'assessment_id', assessment_id, 'building_id', building_id,
      'image_layer_id', image_layer_id, 'damage_class', damage_class,
      'damage_class_name', damage_class_name, 'confidence', confidence,
      'created_at', created_at, 'updated_at', updated_at))))
FROM hg_damage_results WHERE assessment_id = 'ast-…';
```

---

## Pipeline tables

The pipeline uses these tables to run an assessment and to drive the review, statistics, map and history features. All of them are created by `schema.sql`.

### `hg_buildings`: footprints and current damage

There is one row per building per image layer. The imagery-prep workflow loads the footprints. The damage columns hold the latest published result: a `completed`, non-rejected result from the most recent run.

| Column | Type | Meaning |
|---|---|---|
| `building_id`, `image_layer_id` | `TEXT` | Primary key |
| `project_id` | `TEXT` | Project |
| `geometry` | `GEOMETRY(Geometry,4326)` | Footprint polygon |
| `subtype`, `class` | `TEXT` | Source footprint attributes |
| `attributes` | `JSONB` | Extra source attributes, such as TWDB use type, population or SVI |
| `footprint_source`, `footprint_version` | `TEXT` | Which footprint dataset the row came from |
| `damage_class`, `damage_class_name`, `confidence` | | Current (latest published) result |
| `result_status` | `TEXT` | Status of the current result |
| `review_status` | `TEXT` | `unclassified`, `pending_review`, `accepted` or `rejected` |
| `last_assessment_id` | `TEXT` | The run that wrote the current result |
| `imagery_updated_at` | `TIMESTAMPTZ` | When the imagery under the building last changed. A result older than this is stale. |
| `updated_at` | `TIMESTAMPTZ` | When the current result was written |

Indexes: a GiST index on `geometry`, a partial GiST index on `geometry` where `damage_class IS NOT NULL`, and a btree index on `image_layer_id`.

### `hg_imagery`: TIF catalogue

There is one row per post-event GeoTIFF in a layer. An imagery update deactivates the rows it replaces instead of deleting them.

Columns: `imagery_id` (PK), `project_id`, `image_layer_id`, `file_uri`, `footprint` (valid-pixel outline, any geometry type), `crs`, `transform` (GDAL geotransform), `width`, `height`, `pixel_size_x`, `pixel_size_y`, `band_count`, `dtype`, `nodata`, `event_id`, `role`, `source_version`, `active`, `retired_at`, `created_at`.

`(image_layer_id, file_uri)` is unique.

### `hg_assessments`: one row per run

Holds the drawn AOI, its configuration, the model version, progress counters and the run status: `submitted` → `discovering` → `tiling` → `running` → `aggregating` → `completed`, `completed_with_errors`, `failed`, `cancelled` or `rejected`.

Columns: `assessment_id` (PK), `project_id`, `image_layer_id`, `event_id`, `name`, `aoi_geometry`, `aoi_area_km2`, `inclusion_policy`, `status`, `config` (JSONB), `model_repo`, `model_digest`, `preprocessing_version`, `eligible_buildings`, `total_units`, `completed_units`, `failed_units`, `submitted_by`, `error`, `created_at`, `updated_at`, `completed_at`.

### Run plumbing

The pipeline alone writes and reads these tables. All of them cascade-delete with their run.

| Table | One row per | Columns |
|---|---|---|
| `hg_batches` | GPU task | `batch_id` (PK), `assessment_id`, `status`, `attempts`, `runner_job_id`, `runner_task_id`, `lease_expires_at`, `error`, `created_at`, `updated_at` |
| `hg_processing_units` | 1024×1024 tile window | `unit_id` (PK), `assessment_id`, `imagery_id`, `batch_id`, `col_off`, `row_off`, `width`, `height`, `bounds`, `kind`, `status`, `attempts`, `valid_pixel_fraction`, `error` |
| `hg_unit_buildings` | window ↔ building link | `unit_id`, `building_id` (PK), `coverage_fraction` |
| `hg_prediction_evidence` | raw prediction for a building in one window | `assessment_id`, `building_id`, `unit_id` (PK), `probs` (5 class probabilities), `class`, `confidence`, `coverage_fraction`, `valid_pixel_fraction`, `created_at` |

### `hg_damage_assessments`: per-building result with status and review

When a building appears in several windows, aggregation picks one result for it: highest coverage first, then highest confidence, then lowest window ID. This table stores that result together with its status and the analyst's review.

It differs from `hg_damage_results` in two ways:
- It also has rows for buildings that couldn't be scored, with a NULL class.
- It carries the status and review columns that the Accept/Reject panel, statistics, map layer and building history use.

Columns: `assessment_id`, `building_id` (PK), `image_layer_id`, `damage_class`, `damage_class_name`, `confidence`, `damage_percentage` (always NULL), `result_status` (`completed`, `uncertain`, `insufficient_data` or `failed`), `boundary_intersecting`, `aoi_overlap_fraction`, `winning_unit_id`, `model_digest`, `preprocessing_version`, `footprint_version`, `review_status`, `reviewed_by`, `reviewed_at`, `created_at`, `updated_at`.

---

## Flow of one run

```
hg_assessments (submitted)
  → hg_processing_units + hg_unit_buildings + hg_batches   (tiling)
  → hg_prediction_evidence                                  (GPU batches)
  → hg_damage_assessments                                   (aggregating)
  → hg_damage_results       ← the run's output
  → hg_buildings damage_*   (current map layer)
hg_assessments (completed)
```
