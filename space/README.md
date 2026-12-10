---
title: PipelineDoctor
emoji: 🩺
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: apache-2.0
short_description: Diagnose failed data-pipeline logs and learn from fixes
---

# PipelineDoctor demo

Paste a failed ADF / dbt / Snowflake / Kafka / Spark / Airflow log and get a structured diagnosis.
If the answer is wrong, save a correction: similar logs immediately reuse it as few-shot context
(adaptive case memory), and exported corrections feed the next fine-tuning round.

Set the Space variable `MODEL_ID` to your model repo (e.g. `your-hf-username/pipelinedoctor-qwen2.5-1.5b`).
On the free CPU tier one diagnosis takes roughly 20-60 s; a 0.5B variant is faster.
