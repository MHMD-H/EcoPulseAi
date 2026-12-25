# Agent instructions — Phase 1: Urgent Fixes

These rules apply to every change made for [task.md](task.md).

## Scope and preservation

1. Work on one listed P0 defect at a time. Identify its observable failure, affected functions and acceptance tests before editing. Read the assigned installed skills from the paths in task.md.
2. Modify existing code in place. Do not create replacement implementations, parallel pipelines, new application files, scaffolding or a second version of the project. Reuse existing functions and data.
3. Do not change unrelated code, formatting, comments, imports, dependencies, configuration, generated files or model artifacts. Preserve all pre-existing user edits. Never revert the working tree to obtain a clean diff.
4. Preserve the directory layout, existing syntax patterns, naming, indentation, function style and public interfaces. Change a contract only where a listed defect requires it. Update affected callers and test compatibility in the same fix.
5. Keep the solution simple and flexible. Prefer direct control flow, small focused edits and explicit inputs. Reuse an existing calculation instead of duplicating it. Introduce an abstraction only when needed to remove duplication in the affected path.
6. No unrelated refactoring, framework migration, database setup, agent implementation, RAG, model retraining or visual redesign. Record newly discovered unrelated issues separately without fixing them in this phase.

## Mandatory test cycle

1. For every changed behavior, add a focused regression case to the existing relevant test suite. If no matching test file exists, put a repeatable inline test command and its assertions under that ID in task.md and run it without creating files. Keep test logic out of production code.
2. Run the case against the original behavior and confirm it fails for the expected reason. A missing dependency or broken test setup does not demonstrate the defect.
3. Make the smallest in-place correction. Run the same case again. Cover the normal path, affected edge cases and any changed error handling. Use deterministic inputs and explicit expected outputs.
4. Exercise each affected layer. Check Python calculations directly, API contracts through FastAPI tests, and browser-visible behavior with the installed webapp-testing skill. Verify cross-layer agreement whenever values pass between layers.
5. Run related regression tests after each fix and the combined checks at the end. Never weaken assertions, suppress failures or substitute a successful import for a behavior test.

## Before marking an item complete

- Inspect the changed lines and confirm every edit maps to the active P0 item. Preserve unrelated changes already present in the same files.
- Update task.md with the ID, files touched, exact commands, expected and observed outcomes, and any remaining limitation. Mark only verified checkboxes.
- If a test cannot run or a correction requires a new file or unrelated change, leave the affected item open, document the blocker and continue with independent items. Do not claim unverified results.


## Phase 2 — ML Pipeline Refactoring

The user authorized moving existing ML files into folders, necessary related imports and path changes, deleting verified disposable generated content, and retraining/evaluating models. These permissions supersede the Phase 1-specific layout, artifact and refactoring restrictions for ML-01 through ML-07 only. Apply the original scope, simplicity, preservation and test rules to each ML task. Organize and modify the existing scripts. A focused extraction such as the shared model strategy module is permitted when it replaces duplicated existing logic. Dedicated regression tests, metrics and versioned artifacts are permitted. Preserve the original dataset, previous models, existing user changes and unrelated UI/backend functionality. Verify references before removing obsolete generated files. Keep the public API stable and document commands and observed results in task.md after each task. Select models using validation before computing held-out metrics; label previously examined data and synthetic anomaly results accurately.


## Phase 3 — Backend Refactoring

The user authorized reorganizing the existing backend into folders and extracting its existing logic into focused modules, adding typed API endpoints from the technical review and tests. These permissions supersede the Phase 1-specific fixed layout restrictions for BE-01 through BE-06 only. Keep one analysis implementation and reuse the existing ML and carbon calculations. Preserve GET/POST /run, the root app entrypoint and dashboard behavior. Use a read-only historical JSON repository and dependency injection; leave persistent storage and AI assistant work to their future phases. Do not change models, training, data files, frontend design or unrelated configuration. Add behavior tests at public service and HTTP seams; update task.md after verifying each task.


## Phase 4 — SQLite & SQLAlchemy Integration

The approved design authorizes database schema/migration files, the five repository modules, local import/publication commands, a generated database and tests. The Phase 1 layout restrictions do not prevent these scoped additions. Use the current reading schema, existing analysis and carbon logic, dependency injection and explicit transactions. Preserve historical source data, trained model binaries, frontend and HTTP contracts. Keep deployed SQLite read-only, avoid public write endpoints and separate source revisions using source identity. Reject conflicting or incomplete data before publication. Test tables, repository operations, import/publish, HTTP and browser paths; update task.md with evidence.

## Phase 4 follow-up — SQLite-only organization

The user authorized moving the historical repository into repositories/, moving the three services into services/, removing the JSON runtime adapter and the old root modules, and updating their callers, tests and documentation. The original JSON file remains an offline import source. Keep HTTP contracts and the existing published DB/models intact. Verify all routes against SQLite, including missing database errors, and log test outcomes in task.md.

## Phase 5 — Data Ingestion & Customer Data Processing

The user authorized customer CSV ingestion, isolated local SQLite snapshots, typed API routes, minimal upload and reset controls, and tests. Reuse the existing trained models, feature pipeline, repositories and publication service. Keep the original demo as anonymous default and never overwrite it or expose another customer's dataset by a guessed ID. Validate rather than silently fabricate measurements, preserve zero and missingness, keep API errors safe and avoid unrelated UI changes. Only publish a complete snapshot after transaction success. Keep old source files/model artifacts intact. Test each operation, regressions and browser behavior and update task.md.
