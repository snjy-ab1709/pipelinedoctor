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

Set the Space variable `MODEL_ID` to your model repo (e.g. `Snjy1728/pipelinedoctor-qwen2.5-1.5b`).
Runs on ZeroGPU (free tier): a GPU is attached only while a diagnosis is being generated, so answers take a few seconds after a short warm-up.
