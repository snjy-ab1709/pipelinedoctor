# HackCulture submission text

**Theme / Problem statement:** Build, Customize & Release Your Model

## Project title

PipelineDoctor: an adaptive small LLM that diagnoses data-pipeline failures

## Briefly describe your idea

Data engineers spend hours every week reading cryptic failure logs from Azure Data Factory, dbt, Snowflake, Kafka, Spark and Airflow. PipelineDoctor is a small language model (Qwen2.5-1.5B, LoRA fine-tuned on a single free T4 GPU) that reads a raw log and returns a structured diagnosis: failure category (13 classes), platform, severity, whether a retry will help, the specific root cause (naming the exact table, column, file or host), and actionable fix steps.

**Dataset:** I built and released a new labeled dataset of ~5,100 synthetic pipeline-failure logs from 130 realistic error templates with entity slot-filling and log noise. 20% of templates are held out for testing, so evaluation measures generalization to unseen error phrasings, not memorization. A TF-IDF baseline scores 100% on seen templates but only 64% on unseen ones. The fine-tuned model is compared against both that baseline and the zero-shot base model.

**Adaptive intelligence:** the model reports a confidence score and flags uncertain answers. When an engineer corrects a diagnosis, the correction goes into a case memory, and similar future logs retrieve it as few-shot context. The model adapts instantly, without retraining. Corrections are also exported and merged back into the training data for the next fine-tune (a continuous-learning loop).

**Released:** dataset and training notebook on Kaggle, model and live Gradio demo on Hugging Face, and full reproducible code on GitHub.

*(Optionally add one sentence with your headline number after training, for example: "On unseen error templates, fine-tuning raised category accuracy from X% (base model) to Y%.")*

## Links

- GitHub: https://github.com/snjy-ab1709/pipelinedoctor
- Kaggle: https://www.kaggle.com/code/sanjay1728/pipelinedoctor-finetune
- Hugging Face: https://huggingface.co/snjy1728/pipelinedoctor-qwen2.5-1.5b
- Additional URL: https://www.kaggle.com/datasets/sanjay1728/pipelinedoctor-data-pipeline-failure-logs (dataset). Put the demo Space link https://huggingface.co/spaces/snjy1728/pipelinedoctor in the description if there's no other field.

---

# LinkedIn post (draft)

🩺 I taught a small LLM to debug data pipelines.

If you work in data engineering, you know the 2 AM routine: a pipeline fails, and you're digging through ADF, dbt or Snowflake logs to work out *what* broke and *why*.

For the Adaptive Intelligence Challenge by HackCulture, I built **PipelineDoctor**:

🔹 **A new dataset:** ~5,100 labeled failure logs across ADF, dbt, Snowflake, Kafka, Spark and Airflow (13 failure types), with held-out error formats to test real generalization
🔹 **A fine-tuned model:** Qwen2.5-1.5B with LoRA, trained on a single free Kaggle GPU, that returns the root cause, severity, retry advice and fix steps as JSON
🔹 **It adapts:** correct a wrong answer once, and similar failures are diagnosed correctly right away, with no retraining. Corrections also feed the next training round.

📊 A keyword classifier scored 100% on error formats it had seen, but only 64% on new ones. That gap is exactly what the LLM is for. [add your fine-tuned result here]

Try it, and break it with your own logs 👇
🤗 Demo: https://huggingface.co/spaces/snjy1728/pipelinedoctor
📦 Model: https://huggingface.co/snjy1728/pipelinedoctor-qwen2.5-1.5b
📊 Dataset: https://www.kaggle.com/datasets/sanjay1728/pipelinedoctor-data-pipeline-failure-logs
💻 Code: https://github.com/snjy-ab1709/pipelinedoctor

What error message has cost you the most hours? I'd like to add it to the dataset.

#HackCulture #AdaptiveIntelligence #DataEngineering #LLM #FineTuning #HuggingFace #Kaggle #dbt #Snowflake #AzureDataFactory #MLOps

---

# X / Twitter (optional)

Built PipelineDoctor 🩺: a 1.5B LLM fine-tuned to diagnose failed data pipelines (ADF, dbt, Snowflake, Kafka, Spark, Airflow). It returns the root cause and fix steps, and adapts from your corrections instantly.
Dataset + model + demo 👇 #HackCulture #AdaptiveIntelligence
https://huggingface.co/spaces/snjy1728/pipelinedoctor
