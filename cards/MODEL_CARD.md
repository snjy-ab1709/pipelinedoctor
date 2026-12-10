---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: transformers
pipeline_tag: text-generation
language: [en]
tags: [lora, peft, data-engineering, log-analysis, root-cause-analysis, dataops, structured-output]
---

# PipelineDoctor (Qwen2.5-1.5B, LoRA fine-tuned)

This model diagnoses failed data-pipeline logs from **Azure Data Factory, dbt, Snowflake, Kafka, Spark and Airflow**. It returns JSON with `category` (13 classes), `platform`, `severity`, `retryable`, a specific `root_cause` and `fix_steps`.

## Quick start

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import json

repo = "snjy1728/pipelinedoctor-qwen2.5-1.5b"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype="auto", device_map="auto")

SYSTEM = "<copy SYSTEM_PROMPT from src/pd_common.py: https://github.com/snjy-ab1709/pipelinedoctor>"
log = "000904 (42000): SQL compilation error: error line 12 at position 7\ninvalid identifier 'DELIVERY_END'"
msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "Pipeline log:\n" + log}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=320, do_sample=False)
print(json.loads(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
```

Use the exact system prompt from the repo. The model was trained with it.

## Training

- **Data:** PipelineDoctor dataset (https://www.kaggle.com/datasets/sanjay1728/pipelinedoctor-data-pipeline-failure-logs), about 3,600 training examples. It is synthetic, with 13 categories and 130 templates, and 20% of templates are held out for testing.
- **Method:** LoRA (r=16, α=32, dropout 0.05) on the q, k, v, o, gate, up and down projections. 2 epochs, LR 2e-4 cosine, effective batch 16, fp16, one T4 GPU. Loss on answer tokens only.

## Evaluation (stratified 300-example test sample)

| Metric | Base (zero-shot) | Fine-tuned |
|---|---|---|
| Valid JSON | *fill in* | *fill in* |
| Category accuracy, seen templates | *fill in* | *fill in* |
| Category accuracy, **unseen templates** | *fill in* | *fill in* |
| Root-cause token F1 | *fill in* | *fill in* |
| Entity recall (names the right object) | *fill in* | *fill in* |

For reference, a TF-IDF + logistic regression baseline reaches 1.00 accuracy on seen templates but only 0.64 on unseen ones.

## Intended use and limitations

The model is a triage assistant for data or on-call engineers. Its training data is synthetic, so expect lower accuracy on proprietary error formats. The companion demo includes a correction memory that adapts to these. Review fix steps before acting in production. No personal or company data was used.
