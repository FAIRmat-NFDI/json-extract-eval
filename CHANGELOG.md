# Changelog

## 0.1.0 (unreleased)

First public release.

This is an alpha release. The API is not settled, and later releases may
contain backward-incompatible changes.

### Features

- Per-field precision, recall and F1 for LLM JSON extraction, per record and
  aggregated over a run.
- Evaluation config lives in the JSON schema as `x-eval-*` keys.
- Built-in comparators: `exact`, `numeric` (relative and absolute tolerance),
  `oneof`, and `semantic` (LLM judge, optional `groq` extra).
- Custom comparators, batch comparators and compound comparators for sibling
  fields.
- Array alignment: ordered, key-field, or Hungarian matching.
- Transforms applied before comparison.
- Post-processing of results before metrics are computed, for example the
  null and empty-value policy `reclassify_nulls`.
- Schema helpers: `infer_schema`, `resolve_schema_references`,
  `annotate_xeval`, `validate_gold`.

### Known limitations

- Skipped fields (`x-eval-skip`) are excluded from all metrics, but their
  `FieldResult.score` is `0.0`. The number has no meaning; read `status`
  instead. See
  [#25](https://github.com/FAIRmat-NFDI/json-extract-eval/issues/25).
- The comparator registry, the transform registry and the type defaults are
  process-wide state and are not thread-safe. See
  [#46](https://github.com/FAIRmat-NFDI/json-extract-eval/issues/46).
