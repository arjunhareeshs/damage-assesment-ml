<div align="center">

# HASTE × DamageTriageFormer
### Large-AOI Building Damage Assessment — Development Status

![Backend](https://img.shields.io/badge/Backend-Complete-brightgreen)
![Testing](https://img.shields.io/badge/Manual%20Test-216%20buildings-brightgreen)
![Frontend](https://img.shields.io/badge/Frontend%20Check-In%20Progress-orange)
![Deployment](https://img.shields.io/badge/Deployment-Pending-lightgrey)

</div>

---

## Demo video

Full walkthrough of a Large-AOI run (draw AOI → assess → review the damage map):

<div align="center">

[![HASTE demo video — click to watch](https://drive.google.com/thumbnail?id=1RZtzwX3VVXech7m0TvjqYD4X_UOX3Xc7&sz=w1200)](https://drive.google.com/file/d/1RZtzwX3VVXech7m0TvjqYD4X_UOX3Xc7/view?usp=sharing)

**[▶ Watch the demo on Google Drive](https://drive.google.com/file/d/1RZtzwX3VVXech7m0TvjqYD4X_UOX3Xc7/view?usp=sharing)**

</div>

> GitHub and most markdown viewers cannot play Drive videos inline, so the thumbnail above is a clickable link. If the thumbnail does not load, the Drive file's sharing is probably not set to "Anyone with the link"; the text link still works for people who have access.

---

## 1. Where we are

| # | Stage | Status |
|---|-------|--------|
| 1 | Evaluate candidates & choose architecture | ✅ Done |
| 2 | Integrate HASTE shell with DamageTriageFormer | ✅ Done |
| 3 | Containerised local environment | ✅ Done |
| 4 | Large-AOI pipeline (backend) | ✅ Done |
| 5 | REST API | ✅ Done |
| 6 | Frontend integration | ✅ Built, 🔄 **check in progress** |
| 7 | Data acquisition tooling | ✅ Done |
| 8 | Verification & manual testing | ✅ Done (216 buildings) |
| 9 | **Frontend check for visualisation** | 🔄 **Remaining** |
| 10 | **Deployment** | ⏳ After stage 9 |

---

## 2. Completed stages

### Stage 1 — Candidate evaluation and architecture choice
Three systems were compared: DAHiTra, HASTE and DamageTriageFormer (DTF). The decision was a hybrid, referred to as **Option B**: HASTE's map, UI, ingestion and reporting, driven by DTF's pretrained 5-class damage inference instead of training a model per disaster.

Output classes: *Undamaged · Partial Roof Damage · Total Roof Damage · Partial Structural Damage · Total Structural Collapse*, each with a confidence.

Audits are in [docs/audit/](audit/) and [docs/haste-advancement/REPOSITORY_AUDIT.md](haste-advancement/REPOSITORY_AUDIT.md).

### Stage 2 — HASTE ↔ DTF integration
- DTF added under `Haste-DTF/haste-fork/external/damage-triage-former`.
- Whole-layer (`dtf`) and AOI-scoped (`dtf-aoi`) inference paths built first, with PostGIS-backed per-building results and an Accept/Reject review panel.
- These were later **consolidated**: Large-AOI is now the only damage-triage pipeline (commit `19a0dcd`).

### Stage 3 — Containerised environment
- Docker setup: Azurite, PostGIS, TiTiler, Azure Functions API and queue worker, React UI, GPU training/inference container.
- One GPU compose file replaced the earlier variants (`docker-compose.gpu.yml` and `docker-compose.hostcuda.yml` removed).
- The database schema is one file, `db/schema.sql` (reference: `db/SCHEMA.md`), applied automatically on first start. Each run's output is stored in `hg_damage_results`.

### Stage 4 — Large-AOI batched pipeline (backend)
Implementation phases 0–7 in [IMPLEMENTATION_PLAN.md](haste-advancement/IMPLEMENTATION_PLAN.md):

| Phase | Delivered |
|-------|-----------|
| 0 | Audit and specification |
| 1 | ImageNet-normalised preprocessing, AOI validation (max 250 km², EPSG:6933), status models, PostGIS schema for assessments, units, batches, evidence |
| 2 | Imagery catalogue (register individual TIFs, no monolithic mosaic) and streaming footprint loading with canonical building IDs |
| 3 | Window selection, building-to-window association, boundary-building handling, batch grouping |
| 4 | Windowed inference engine (OOM halving 128→64→32→16; GPU only, no CPU fallback), deterministic aggregation (max coverage → max confidence → min unit id), pre/post-processors, queue trigger |
| 5 | REST API (see Stage 5) |
| 6 | Azure Maps UI integration (see Stage 6) |
| 7 | Verification suite |

Robustness covered: lease timeouts and retry for crashed workers, cancellation, zero-building AOIs, all-nodata buildings (`insufficient_data`), buildings split across two TIFs, and per-building footprint alignment.

### Stage 5 — REST API
Azure Functions endpoints for assessment create/get/cancel, AOI preview, buildings, statistics, viewport map data and per-building history.

### Stage 6 — Frontend integration (built)
In the Labeling Tool: AOI polygon/rectangle drawing, preview modal (area, TIF and building counts), submit, live progress dashboard (3 s polling, cancel), map layer (buildings or cluster bubbles per viewport), and a read-only building result panel with history. Review status support was added in migration `0007`.

### Stage 7 — Data acquisition tooling (`usables/`)
- `download_noaa_eri.py`: resumable, verified download of NOAA Emergency Response Imagery.
- `download_noaa_texas_cities.py`: Texas city-level imagery.
- `download_twdb_buildings.py`, `convert_twdb_to_geoparquet.py`: Texas building footprints.
- `download_models.py`, `stage_local_packages.py`: model and package staging.
- `geotest/`: spatial recognition test harness.

### Stage 8 — Verification and testing
- **Automated:** 13-point specification suite (13/13 passing); full core suite 171 tests (163 passed, 8 skipped for cloud-SDK environment reasons, 0 failed).
- **Manual:** one end-to-end run over **216 buildings**, checked by hand.
- Run logs are in `Haste-DTF/haste-fork/hastelib/logs/`.

---

## 3. Remaining work

### Stage 9 — Frontend check for visualisation (next)
Review the portal UI against real results before deployment. Checklist:

- [ ] AOI draw (polygon and rectangle) and preview counts match the backend
- [ ] Progress dashboard: status badges, progress bar, cancel
- [ ] Building colours match the 5 damage classes and result statuses (uncertain, insufficient data)
- [ ] Cluster bubbles ↔ vector buildings switch correctly while zooming and panning
- [ ] Building click panel shows class, confidence and history
- [ ] Statistics panel matches the database counts
- [ ] Performance with the 216-building result set and larger AOIs
- [ ] Browser and viewport check
- [ ] Fix anything found, then re-run the 216-building AOI as a regression check

> There is an uncommitted change in `ui/src/util/api.js`; settle it as part of this stage.

### Stage 10 — Deployment (after Stage 9)
Starts once the frontend check passes.

- [ ] Decide target (Azure Functions / Azure Batch or a single GPU host with the compose stack)
- [ ] Production config and secrets (replace `.env.example` values)
- [ ] Apply `db/schema.sql` to the production database
- [ ] Build and publish images and the `hastegeo` package
- [ ] Load imagery and footprints for the target region
- [ ] Smoke test on the deployed system (repeat the 216-building run)
- [ ] Licensing check: DTF weights and benchmark data are **CC-BY-NC-4.0 (non-commercial)**

---

## 4. Pipeline at a glance

```
Draw AOI ─► Preview ─► Submit ─► Queue worker plans windows & batches
                                        │
                                        ▼
                  GPU task: windowed read ─► DTF forward pass ─► evidence.jsonl
                                        │
                                        ▼
         Aggregate per building ─► PostGIS ─► Map layer, statistics, history
```
