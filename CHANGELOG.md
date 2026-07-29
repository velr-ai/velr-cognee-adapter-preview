# Changelog

## 0.1.0 - 2026-07-29

Initial public preview for `velr-ai/velr-cognee-adapter-preview`.

- Added Velr graph, vector, and BM25/full-text adapter packaging for Cognee.
- Added `configure_velr()` for a small local setup path.
- Added a no-key getting started example that writes graph, vector, and
  full-text data into one shared Velr DB.
- Added adapter unit tests, example coverage, and an opt-in OpenAI-backed
  Cognee ingestion E2E.
- Added preview-only graph adapter benchmark tooling.
- Published under the MIT License.

Known preview limits:

- The preview targets Python 3.12 and 3.13.
- The adapter is intended for local embedded Velr DB files; production
  concurrency and storage behavior should be validated under the target
  service workload.
- Full Cognee ingestion requires a configured LLM and embedding provider.
