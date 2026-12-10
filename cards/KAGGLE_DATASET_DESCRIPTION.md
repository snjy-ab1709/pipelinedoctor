# PipelineDoctor: Data Pipeline Failure Logs (synthetic, labeled)

**Subtitle (Kaggle field):** 5K labeled ADF, dbt, Snowflake, Kafka, Spark and Airflow error logs with root causes and fixes

## About

A labeled dataset for training and benchmarking models that **diagnose data-pipeline failures**. Each row is a realistic error log paired with a structured diagnosis: category, platform, severity, whether a retry helps, the specific root cause, and fix steps.

**Why it's useful:** public log datasets (such as Loghub) cover system logs but not the data stack. This dataset covers the tools data engineers actually debug every day.

## Files

| File | Rows | Notes |
|---|---|---|
| `train.jsonl` | ~3,590 | Seen templates only |
| `validation.jsonl` | ~520 | Seen templates |
| `test.jsonl` | ~1,030 | About half seen and half **held-out templates** (`template_seen_in_train=false`) |
| `taxonomy.json` | 13 | Categories, default severity/retryable, held-out template ids |

## Columns

`id`, `template_id`, `log`, `category`, `platform`, `severity`, `retryable`, `root_cause`, `fix_steps` (list), `target_json` (the full diagnosis as a JSON string, used as the LLM training target), `template_seen_in_train`.

## How it was built

1. 130 error templates across 13 categories and 6 platforms, modeled on real error formats (error codes, messages, stack fragments).
2. Slots (tables, columns, files, hosts, users, query IDs, values) are filled randomly per example. The root cause names the specific entity.
3. Logs are wrapped in noise: INFO lines, mixed timestamp formats, run IDs and retry lines.
4. 20% of templates per category are held out for the test split to measure generalization.
5. Duplicate logs are removed within each split. Fully reproducible with `generate_dataset.py --seed 42`.

## Baseline

TF-IDF (word and character n-grams) with logistic regression: **100%** accuracy on seen templates and **64%** on unseen templates. Keyword models memorize. Can your model generalize?

## License

CC BY 4.0. Fully synthetic: no real company, client or personal data.
