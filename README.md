# 🩺 PipelineDoctor

**A small, fine-tuned LLM that reads a failed data-pipeline log and tells you what broke and how to fix it, and that adapts from engineer corrections.**

Data engineers lose hours every week reading cryptic failures from Azure Data Factory, dbt, Snowflake, Kafka, Spark and Airflow. PipelineDoctor turns a raw log into a structured diagnosis:

```json
{
  "category": "SCHEMA_DRIFT",
  "platform": "adf",
  "severity": "high",
  "retryable": false,
  "root_cause": "Mapped column 'delivery_end' is missing from the source data in Copy_Raw_To_Stage.",
  "fix_steps": [
    "Compare the current source schema with the expected target schema",
    "Re-import the schema in the dataset and fix the Copy activity column mapping",
    "Update the mapping/model for the added, removed or renamed column and backfill if needed"
  ]
}
```

| | Link |
|---|---|
| 📊 Dataset (Kaggle) | https://www.kaggle.com/datasets/sanjay1728/pipelinedoctor-data-pipeline-failure-logs |
| 📓 Training notebook (Kaggle) | https://www.kaggle.com/code/sanjay1728/pipelinedoctor-finetune |
| 🤗 Model | https://huggingface.co/Snjy1728/pipelinedoctor-qwen2.5-1.5b |
| 🎬 Demo video | [results/PipelineDoctor_demo.mp4](results/PipelineDoctor_demo.mp4) |
| 💻 Code (GitHub) | https://github.com/snjy-ab1709/pipelinedoctor |

---

## Why it's "adaptive"

There are two adaptation loops:

1. **Fast loop (instant, no retraining).** When an engineer corrects a wrong diagnosis in the demo (see the demo video), the correction is stored in a case memory. For every new log, the most similar past corrections are retrieved (TF-IDF cosine ≥ 0.35) and given to the model as few-shot examples. The next similar failure is diagnosed correctly right away.
2. **Slow loop (permanent).** Corrections are exported (`feedback.jsonl`), merged into the training data with `data/merge_feedback.py` (up-weighted ×3), and the model is fine-tuned again.

The model also reports a **confidence score** (geometric-mean token probability). Low-confidence answers are flagged for human review, so engineers know when to check.

## Dataset

- **~5,100 examples**, **13 failure categories** and **6 platforms**, built from **130 realistic error templates** with entity slot-filling: tables, columns, files, hosts, users, query IDs.
- Logs are wrapped in realistic noise, such as INFO lines, timestamps, run IDs and retry lines.
- **Held-out templates:** 20% of each category's templates appear **only in the test split**. The test set therefore measures generalization to *unseen error phrasings*, not memorization.
- Labels include a `root_cause` that names the specific object in the log, so the model must *extract* information, not just classify.
- 100% synthetic. No company or client data.

Categories: `AUTH_FAILURE`, `PERMISSION_DENIED`, `SCHEMA_DRIFT`, `DATA_TYPE_MISMATCH`, `CONSTRAINT_VIOLATION`, `SOURCE_NOT_FOUND`, `TIMEOUT`, `RESOURCE_EXHAUSTED`, `NETWORK_CONNECTIVITY`, `UPSTREAM_DEPENDENCY`, `SYNTAX_COMPILATION`, `CONCURRENCY_LOCK`, `THROTTLING`.

## Results

Test set: 1,029 examples, about half with **unseen** templates (error formats never shown in training). The LLMs were evaluated on a stratified sample of 300 (150 seen, 150 unseen); the TF-IDF baseline on the full test set.

**Category accuracy**

| Model | Seen formats | **Unseen formats** |
|---|---|---|
| TF-IDF + logistic regression (CPU) | 100.0% | 64.1% |
| Qwen2.5-1.5B-Instruct, zero-shot | 56.7% | 50.0% |
| **PipelineDoctor (LoRA fine-tuned)** | **97.3%** | **78.7%** |

**All metrics, base vs fine-tuned (unseen formats)**

| Metric | Base | Fine-tuned |
|---|---|---|
| Valid JSON | 98.0% | 98.7% |
| Category accuracy | 50.0% | **78.7%** |
| Platform accuracy | 62.7% | **96.0%** |
| Severity accuracy | 29.3% | **90.7%** |
| Retry advice accuracy | 38.0% | **96.7%** |
| Root-cause token F1 | 0.22 | 0.29 |
| Entity recall (names the right object) | 0.35 | 0.31 |

On seen formats, root-cause token F1 is 0.96 and entity recall 0.93.

**Takeaways**
- Fine-tuning lifts category accuracy on unseen error formats from 50% to 79%, well above the 64% keyword baseline, which only memorizes phrasings it has seen.
- Severity and retry advice become reliable (91% and 97% on unseen formats, up from 29% and 38%).
- **Honest weak spot:** on unseen formats, the root-cause sentence improves only slightly and names the exact object less often than the base model. The model tends to reuse the phrasing of training templates instead of extracting the new entity. That's the next thing to fix (more varied root-cause wording in the data, fewer epochs), and it is where the adaptive correction memory helps in practice.

Full numbers: `results/metrics.json`.

## Training

- Base: `Qwen/Qwen2.5-1.5B-Instruct`
- LoRA r=16, α=32, dropout 0.05, on all attention and MLP projections
- 2 epochs, LR 2e-4 (cosine), effective batch 16, fp16
- Loss is computed only on the answer tokens
- Hardware: one Kaggle T4 GPU (~20–40 minutes)

## Repository layout

```
data/generate_dataset.py     synthetic dataset generator (templates, slots, held-out split)
data/merge_feedback.py       slow adaptation loop: merge corrections into training data
baseline/baseline_tfidf.py   classical baseline + metrics
src/pd_common.py             prompt, JSON parsing, metrics (shared everywhere)
notebooks/pipelinedoctor_finetune.ipynb   Kaggle notebook: eval -> LoRA -> eval -> push to Hub
space/                       Gradio demo with confidence + case memory (run locally, on Kaggle with share=True, or on a Hugging Face Space)
results/                     metrics.json and the demo video
```

## Reproduce

```bash
pip install scikit-learn pandas
python data/generate_dataset.py --n 5200 --seed 42 --out data/output
python baseline/baseline_tfidf.py --data data/output
# then run notebooks/pipelinedoctor_finetune.ipynb on a GPU (Kaggle T4)
```

## Limitations

- The training data is synthetic. Real logs are messier and include proprietary error codes. The adaptive loop is how the model closes that gap.
- Fix steps are general guidance, not automated remediation. Always review before acting in production.
- On error formats it has never seen, the category is usually right (79%), but the root-cause sentence is often generic. Check the named object against the log.
- English logs only. Logs are truncated to 1,800 characters.

## License

Code: Apache-2.0. Dataset: CC BY 4.0. Base model: Qwen2.5 license (Apache-2.0).
