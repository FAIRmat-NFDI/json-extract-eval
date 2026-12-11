# JSON Extract Eval

json-extract-eval gives you per-field precision/recall/F1 for LLM JSON extraction.

> **Status: alpha.** The API is not settled, and later releases may contain
> backward-incompatible changes. See the [changelog](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/CHANGELOG.md).

## Why This Package

When an LLM extracts structured data from text, you need to know: how good is it?
Exact match against a gold JSON is useless -- `"New York"` vs `"NYC"`, `42` vs `42.0`
are semantically equivalent but fail string equality. And a single overall score tells
you nothing about which fields are wrong or how they are wrong.

This package helps you:
- Optimize prompts for LLM data extraction
- Compare models for extraction quality
- Compare extraction pipelines end to end

## What It Provides

- **Per-field evaluation.** Each field is scored independently with its own comparator
  and transform chain. Custom comparators can be registered for domain-specific needs.
- **Type-aware and semantic comparison.** Built-in `exact`, `numeric` and `oneof`
  comparators, plus `semantic`, an LLM judge for free-text fields where paraphrases count
  as correct.
- **Diagnostic metrics.** Precision, recall, and F1 per record and per field. Trace
  exactly which fields were missed (omissions), invented (hallucinations), or wrong
  (mismatches).
- **Array alignment.** Ordered, key-field, or Hungarian bipartite matching for arrays
  where element order may differ.
- **Post-processing.** Reclassify results before metrics are computed, for example
  treating null values as absent.
- **Single source of truth.** All evaluation config lives in the schema as `x-eval-*`
  extension keys. One file, no drift.

## Installation

```bash
pip install json-extract-eval              # core only
pip install "json-extract-eval[groq]"      # + LLM semantic judge (Groq client)
```

Requires Python >= 3.11.

For development, install from a clone:

```bash
pip install -e ".[dev,groq]"
```

## Quick Start

```python
from json_extract_eval import evaluate, infer_schema, annotate_xeval, parse_eval_schema, validate_gold

gold = [
    {"method": "sputtering", "temperature": 300, "lab_id": "A1"},
    {"method": "evaporation", "temperature": 450, "lab_id": "B2"},
]
extracted = [
    {"method": "sputtering", "temperature": 301, "lab_id": "A1"},
    {"method": "evaporation", "temperature": 460, "lab_id": "B3"},
]

# 1. Infer schema from gold, add eval defaults
eval_schema = infer_schema(gold)
annotate_xeval(eval_schema)

# 2. Review and customize eval_schema (edit x-eval-* keys)

# 3. Validate gold against eval_schema to catch errors and omissions
# and parse schema to ensure no errors before evaluation.
parse_eval_schema(eval_schema)
validate_gold(gold, eval_schema)

# 4. Evaluate
result = evaluate(gold, extracted, schema=eval_schema)
print(f"F1: {result.mean_f1:.2f}")
print(f"Precision: {result.mean_precision:.2f}")
print(f"Recall: {result.mean_recall:.2f}")

for path, agg in result.per_field.items():
    print(f"  {path}: score={agg.mean_score:.2f}  matches={agg.matches}  "
          f"mismatches={agg.mismatches}  omissions={agg.omissions}")
```

Output:

```
F1: 0.50
Precision: 0.50
Recall: 0.50
  lab_id: score=0.50  matches=1  mismatches=1  omissions=0
  method: score=1.00  matches=2  mismatches=0  omissions=0
  temperature: score=0.00  matches=0  mismatches=2  omissions=0
```

`temperature` scores 0 because numbers are compared exactly by default. Step 2 is where
you would add a tolerance.

If you already have a JSON Schema, start from `resolve_schema_references(schema)` instead
of `infer_schema(gold)`.

For more details, please check [examples](https://github.com/FAIRmat-NFDI/json-extract-eval/tree/main/examples).

---

## Key Concepts

### Terminology

| Term | Meaning |
|------|---------|
| **Gold** | Ground truth JSON instances (what the correct extraction looks like) |
| **Extracted** | LLM-produced JSON instances (what the extractor actually output) |
| **Resolved schema** | A simplified JSON schema with only `type`, `properties`, and `items` -- no `$ref`, `allOf`, `anyOf`, etc. |
| **Eval schema** | A resolved schema annotated with `x-eval-*` keys that tells the evaluator how to compare each field |

### Default Field Statuses

Every leaf field gets one of these statuses after scoring:

| Status | What happened                                                               | Effect on metrics |
|--------|-----------------------------------------------------------------------------|-------------------|
| **match** | Both sides present, values equivalent                                       | Raises both precision and recall |
| **mismatch** | Both sides present, values differ                                           | Lowers both precision and recall |
| **omission** | In gold but missing key from extracted                                      | Lowers recall only |
| **hallucination** | Key not in gold but present in extracted, or not in schema but in extracted | Lowers precision only |
| **skipped** | Field marked `x-eval-skip: true`                                            | Excluded from all metrics |
| **batch_error** | Batch comparator failed for this field                                       | Excluded from all metrics |

Field statuses can be changed by post-processors before metrics are computed.

### Scoring: Precision, Recall, F1

**Precision** = matches / (matches + mismatches + hallucinations).

**Recall** = matches / (matches + mismatches + omissions).

**F1** = 2 * precision * recall / (precision + recall).

These three are computed for each record. One call to `evaluate()` scores a whole
dataset, and its overall metrics (`mean_precision`, `mean_recall`, `mean_f1`) are the
arithmetic mean of the per-record values.

### The Scoring Table

| In schema? | Gold has field? | Extracted has field? | Result |
|------------|-----------------|----------------------|--------|
| Yes | Yes | Yes | match or mismatch |
| Yes | Yes | No | omission |
| Yes | No | Yes | hallucination |
| Yes | No | No | no result |
| No | Yes | Yes/No | skipped |
| No | No | Yes | hallucination |
| No | No | No | no result |

**Important:**

- By default, all gold fields must be defined in the eval schema, so the evaluator knows
  how to score them.
- A gold instance can omit a field that is in the schema. It simply won't be scored for
  that record.
- `validate_gold()` raises an error if gold has fields not in the schema.

---

## Comparators

Built-in comparators (registered by default):

| Comparator | Use case | Score |
|------------|----------|-------|
| [`exact`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/comparators/exact.py#L6) | Booleans, enums, IDs, short strings | 0 or 1. Strict type and value equality. |
| [`numeric`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/comparators/numeric.py#L7) | Numbers | 0 or 1. Within tolerance = 1, outside = 0. Default: exact equality. |
| [`oneof`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/comparators/oneof.py#L6) | Fields with known acceptable synonyms | 1 if extracted matches any value in list, 0 otherwise. |

Provided batch comparator (must be registered by the user before use):

| Comparator | Use case | Score |
|------------|----------|-------|
| [`semantic`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/batch/semantic_comparator.py#L29) | Free-text fields (paraphrases, synonyms) | 0 or 1. Uses an LLM judge. Short-circuits on exact string match. See [`examples/04_example_semantic`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/04_example_semantic.ipynb). |

Schema examples:

```json
"x-eval-compare": "exact"
"x-eval-compare": {"numeric": {"tolerance": {"rel": 0.01}}}
"x-eval-compare": {"oneof": {"values": ["PVD", "Sputtering", "CVD"]}}
"x-eval-compare": "semantic"
```

### Custom Comparators

Write a function that takes `(gold, extracted, params)` and returns a `ComparatorResult`,
then register it:

```python
from json_extract_eval import ComparatorResult, register

def compare_case_insensitive(gold, extracted, params):
    same = str(gold).lower() == str(extracted).lower()
    return ComparatorResult(score=1.0 if same else 0.0, comparator="case_insensitive")

register("case_insensitive", compare_case_insensitive)
```

Then in the schema: `"x-eval-compare": "case_insensitive"`. With the dict form,
`{"case_insensitive": {...}}`, the inner dict is passed to the function as `params`.

Use `register(..., overwrite=True)` to replace an existing custom registration (e.g. in
notebooks). Built-in comparators (`exact`, `numeric`, `oneof`) cannot be overwritten.

See "Fix 5: Custom Comparator" in
[`examples/02_example_customize.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/02_example_customize.ipynb).

### Container Comparators

A comparator can also sit on an **object or array node**. It then receives the whole dict
or list on each side and returns one result, and the node counts as **one field** in
precision, recall and F1. Its children are not scored individually, and any `x-eval-*`
keys on them are ignored.

Use this when the whole object is the unit of correctness. To couple only a few sibling
fields, use a compound comparator (below).

See "Fix 6: A Comparator on a Container Node" in
[`examples/02_example_customize.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/02_example_customize.ipynb), and the last
section of [`examples/05_example_compound.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/05_example_compound.ipynb) for the
two side by side.

### Batch Comparators

Per-field comparators score one field at a time. **Batch comparators** receive all fields
in a record that use them and score them together in one call. Two use cases:

- **LLM judge** (`semantic`): batches multiple free-text fields into one API call for
  cost efficiency and consistency.
- **Compound comparators** ([`CompoundComparator`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/comparators/comparator.py#L98)): groups sibling fields (e.g. `surname` + `name`) and scores
  them as a unit.

Batch comparators are not registered by default. See [`examples/04_example_semantic.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/04_example_semantic.ipynb) and
[`examples/05_example_compound.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/05_example_compound.ipynb) in the examples.

---

## Transforms

Preprocess both gold and extracted values before comparison. Chained left to right.
Transforms receive every value, including `null`: the built-ins below no-op on
`null` (return it unchanged), while a custom transform may rewrite it (e.g.
`null` -> `""`).

| Transform | Params | What it does |
|-----------|--------|-------------|
| [`lowercase`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/transforms/builtins.py#L5) | -- | Convert to lowercase |
| [`strip`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/transforms/builtins.py#L13) | -- | Strip leading/trailing whitespace |
| [`normalize_whitespace`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/transforms/builtins.py#L22) | -- | Collapse multiple spaces/newlines to single space |
| [`sort_tokens`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/transforms/builtins.py#L33) | -- | Alphabetize whitespace-separated tokens |
| [`round_digits`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/transforms/builtins.py#L44) | `{"digits": int}` | Round numeric value to N decimal places |
| [`type_convert`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/src/json_extract_eval/core/transforms/builtins.py#L99) | `{"to": "float"\|"int"\|"str"\|"bool"}` | Convert value to the given type |

Schema: `"x-eval-transform": ["strip", "lowercase"]`

---

## Array Alignment

Arrays need an alignment step before scoring: which gold element pairs with which
extracted element?

| Strategy | Config | When to use |
|----------|--------|-------------|
| **Ordered** (default) | No `x-eval-align` needed | Order matters (time series, steps) |
| **Key-field** | `{"match_by": "key_field", "key": "name"}` | Elements have a unique ID |
| **Hungarian** | `{"match_by": "hungarian"}` | No unique key, order doesn't matter |

After alignment, matched pairs are scored recursively. Unmatched gold elements are
omissions. Unmatched extracted elements are hallucinations.

See [`examples/03_example_arrays.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/03_example_arrays.ipynb) in the examples.

---

## Post-Processing

Post-processors run after field scoring and can change field statuses before metrics are
computed. Pass one to `evaluate(post_process=...)`.

Two are provided in `json_extract_eval.postprocess`:

- `reclassify_nulls`: treat null or empty values as absent.
- `propagate_batch_errors`: if one field in a batch fails, mark the whole batch as failed.

See [`examples/06_example_postprocess.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/06_example_postprocess.ipynb).

---

## `x-eval-*` Extension Keys

All evaluation config lives in the JSON schema. No separate config file.

| Key | Purpose | Default | Example |
|-----|---------|---------|---------|
| `x-eval-compare` | Which comparator to use | inferred from type | `"exact"`, `{"numeric": {"tolerance": {"rel": 0.01}}}` |
| `x-eval-skip` | Exclude field from scoring | `false` | `true` |
| `x-eval-transform` | Preprocessing chain | none | `["lowercase", "strip"]` |
| `x-eval-align` | Array alignment strategy | ordered | `{"match_by": "key_field", "key": "name"}` |

Config syntax: both `x-eval-compare` and `x-eval-transform` entries use the same two shapes:
- String: `"exact"` (no parameters)
- Single-key dict: `{"numeric": {"tolerance": {"rel": 0.01}}}` (with parameters, value must be a dict)

A field's `type` may also be a list, for nullable or polymorphic (multi-type) fields. See
[`examples/miscellaneous/example_polymorphic_fields.ipynb`](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/examples/miscellaneous/example_polymorphic_fields.ipynb).

---

## Results

### `RunResult`

| Field | Type | Description |
|-------|------|-------------|
| `records` | `list[RecordResult]` | All record results |
| `mean_precision` | `float` | Mean across records |
| `mean_recall` | `float` | Mean across records |
| `mean_f1` | `float` | Mean across records |
| `total_records` | `int` | Number of records evaluated |
| `total_fields` | `int` | Total scored fields |
| `total_omissions` | `int` | Fields missing from extracted |
| `total_hallucinations` | `int` | Extra fields in extracted |
| `total_batch_errors` | `int` | Fields where batch comparator failed |
| `per_field` | `dict[str, FieldAggregation]` | Per-field-path breakdown |

Each `RecordResult` in `records` has `record_id`, `field_results`, `precision`, `recall`
and `f1`.

Each `FieldAggregation` in `per_field` has `mean_score`, `matches`, `mismatches`,
`omissions`, `hallucinations`, `precision`, `recall` and `f1`. This breakdown is the
primary diagnostic view: it tells you which specific fields your extractor struggles with.

---

## API Reference

| Function | Purpose |
|----------|---------|
| `infer_schema(instances)` | Infer resolved schema from gold instances |
| `resolve_schema_references(schema)` | Simplify a complex JSON Schema into a resolved schema |
| `annotate_xeval(schema)` | Add `x-eval-*` defaults to a resolved schema (in-place) |
| `set_type_default(json_type, comparator)` | Change the default comparator for a JSON type |
| `reset_type_defaults()` | Reset type-defaults mapping to built-in defaults |
| `parse_eval_schema(schema)` | Parse and validate eval schema, returns SchemaNode tree |
| `validate_gold(gold, schema, ..., strict_types=False)` | Validate gold against schema (extra-field errors; type mismatches warn by default, or raise when `strict_types=True`) |
| `evaluate(gold, extracted, schema)` | Evaluate gold vs extracted using a reviewed eval schema |
| `register(name, fn, overwrite=False)` | Register a custom comparator |

---

## License

Apache License 2.0. See [LICENSE](https://github.com/FAIRmat-NFDI/json-extract-eval/blob/main/LICENSE).
