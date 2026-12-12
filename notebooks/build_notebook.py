"""Builds pipelinedoctor_finetune.ipynb (Kaggle notebook) from cells below.
pd_common.py is embedded so the notebook is self-contained."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
COMMON = open(os.path.join(HERE, "..", "src", "pd_common.py"), encoding="utf-8").read()

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s.strip("\n")})


md("""
# 🩺 PipelineDoctor — fine-tuning a small LLM to diagnose data-pipeline failures

**Task:** read a failed pipeline log (ADF, dbt, Snowflake, Kafka, Spark, Airflow) and return a structured diagnosis:
`category`, `platform`, `severity`, `retryable`, `root_cause`, `fix_steps`.

**Recipe**
1. Load the PipelineDoctor dataset (synthetic, 13 failure categories, 130 error templates; 20% of templates held out for testing).
2. Evaluate the **base model** zero-shot (same prompt).
3. **LoRA fine-tune** `Qwen2.5-1.5B-Instruct` on a single T4 GPU.
4. Evaluate again — on templates seen in training **and on unseen templates** (generalisation).
5. Push the adapter + merged model to the Hugging Face Hub.

> Kaggle settings: **Accelerator = GPU T4 x2** (we use one GPU), **Internet = On**, add the dataset as input,
> and add a secret named `HF_TOKEN` (Add-ons → Secrets) with a *write* token from huggingface.co/settings/tokens.
""")

code("""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"          # use one T4; avoids DataParallel issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"
!pip install -q -U "peft>=0.11" "accelerate>=0.30"
""")

code("""
# ---------------- configuration ----------------
MODEL_ID      = "Qwen/Qwen2.5-1.5B-Instruct"   # try "Qwen/Qwen2.5-0.5B-Instruct" for a faster/cheaper run
HF_USERNAME   = "Snjy1728"             # <-- change me
HF_REPO       = f"{HF_USERNAME}/pipelinedoctor-qwen2.5-1.5b"
MAX_LEN       = 1024       # tokens per training example
EPOCHS        = 2
LR            = 2e-4
BATCH         = 8
GRAD_ACC      = 2
LORA_R, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05
EVAL_N        = 300        # stratified test sample (half seen / half unseen templates)
GEN_BATCH     = 16
SEED          = 42
""")

md("## Shared helpers (prompt, JSON parsing, metrics)")
code("%%writefile pd_common.py\n" + COMMON)
code("""
import importlib, pd_common
importlib.reload(pd_common)
from pd_common import *
print(SYSTEM_PROMPT[:300], "...")
""")

md("## Load data")
code("""
import glob, json, random
import pandas as pd

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True) or glob.glob(f"**/{name}", recursive=True)
    assert hits, f"{name} not found - did you add the PipelineDoctor dataset as notebook input?"
    return hits[0]

def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]

train_rows = read_jsonl(find("train.jsonl"))
val_rows   = read_jsonl(find("validation.jsonl"))
test_rows  = read_jsonl(find("test.jsonl"))
print(len(train_rows), len(val_rows), len(test_rows))

eval_rows = stratified_sample(test_rows, EVAL_N, seed=SEED)
print("eval sample:", len(eval_rows), "| unseen-template share:",
      sum(not r["template_seen_in_train"] for r in eval_rows) / len(eval_rows))
print(train_rows[0]["log"]); print(train_rows[0]["target_json"])
""")

md("## Load base model")
code("""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.manual_seed(SEED); random.seed(SEED)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16, device_map={"": 0})
print(torch.cuda.get_device_name(0), "| params:", round(model.num_parameters() / 1e9, 2), "B")
""")

md("## Batched generation + evaluation")
code("""
import time
from tqdm.auto import tqdm

@torch.no_grad()
def generate(model, logs, max_new_tokens=320, batch_size=GEN_BATCH):
    model.eval()
    tok.padding_side = "left"
    outs = []
    for i in tqdm(range(0, len(logs), batch_size)):
        prompts = [tok.apply_chat_template(build_messages(l), tokenize=False, add_generation_prompt=True)
                   for l in logs[i:i + batch_size]]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs

def evaluate(model, rows, tag):
    t0 = time.time()
    preds = generate(model, [r["log"] for r in rows])
    scored = [dict(score_one(p, r), seen=r["template_seen_in_train"]) for p, r in zip(preds, rows)]
    res = aggregate(scored)
    res["seconds"] = round(time.time() - t0, 1)
    with open(f"preds_{tag}.jsonl", "w") as f:
        for p, r in zip(preds, rows):
            f.write(json.dumps({"id": r["id"], "pred": p, "gold": r["target_json"]}) + "\\n")
    print(tag, json.dumps(res, indent=1))
    return res, preds

base_res, base_preds = evaluate(model, eval_rows, "base")
print(base_preds[0])
""")

md("## Tokenise for supervised fine-tuning (loss only on the answer)")
code("""
from torch.utils.data import Dataset

class SFTDataset(Dataset):
    def __init__(self, rows):
        self.items = []
        skipped = 0
        for r in rows:
            prompt = tok.apply_chat_template(build_messages(r["log"]), tokenize=False, add_generation_prompt=True)
            full = tok.apply_chat_template(build_messages(r["log"], r["target_json"]), tokenize=False)
            assert full.startswith(prompt), "chat template mismatch"
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            f_ids = tok(full, add_special_tokens=False)["input_ids"]
            if len(f_ids) > MAX_LEN:
                skipped += 1
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.items.append({"input_ids": f_ids, "labels": labels})
        print(f"{len(self.items)} examples, skipped {skipped} > {MAX_LEN} tokens")
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate(batch):
    m = max(len(b["input_ids"]) for b in batch)
    ids  = [b["input_ids"] + [tok.pad_token_id] * (m - len(b["input_ids"])) for b in batch]
    labs = [b["labels"] + [-100] * (m - len(b["labels"])) for b in batch]
    att  = [[1] * len(b["input_ids"]) + [0] * (m - len(b["input_ids"])) for b in batch]
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labs), "attention_mask": torch.tensor(att)}

train_ds, val_ds = SFTDataset(train_rows), SFTDataset(val_rows)
lens = [len(x["input_ids"]) for x in train_ds.items]
print("token length: mean", sum(lens) // len(lens), "max", max(lens))
""")

md("## LoRA fine-tuning")
code("""
from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.config.use_cache = False
lora_cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
model = get_peft_model(model, lora_cfg)
for n, p in model.named_parameters():        # LoRA weights in fp32 so fp16 AMP can unscale grads (T4 has no bf16)
    if p.requires_grad:
        p.data = p.data.float()
model.print_trainable_parameters()

import math
steps_per_epoch = math.ceil(len(train_ds) / (BATCH * GRAD_ACC))
warmup = max(1, int(0.05 * steps_per_epoch * EPOCHS))   # int warmup_steps works on transformers 4.x and 5.x

args = TrainingArguments(
    output_dir="ckpt", num_train_epochs=EPOCHS, learning_rate=LR,
    per_device_train_batch_size=BATCH, per_device_eval_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC,
    lr_scheduler_type="cosine", warmup_steps=warmup, weight_decay=0.0,
    fp16=True, logging_steps=10, eval_strategy="steps", eval_steps=100,
    save_strategy="no", report_to="none", seed=SEED, remove_unused_columns=False,
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collate)
train_out = trainer.train()
print(train_out)
""")

code("""
import matplotlib.pyplot as plt
hist = trainer.state.log_history
tr = [(h["step"], h["loss"]) for h in hist if "loss" in h]
ev = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
plt.figure(figsize=(7, 3.5))
plt.plot(*zip(*tr), label="train loss"); plt.plot(*zip(*ev), "o-", label="validation loss")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title("PipelineDoctor LoRA training"); plt.tight_layout()
plt.savefig("training_curve.png", dpi=150); plt.show()
""")

md("## Evaluate the fine-tuned model")
code("""
model.config.use_cache = True
ft_res, ft_preds = evaluate(model, eval_rows, "finetuned")
print(ft_preds[0])
""")

code("""
metrics = ["valid_json", "category_acc", "platform_acc", "severity_acc", "retryable_acc",
           "root_cause_token_f1", "entity_recall"]
table = []
for split in ["overall", "seen_templates", "unseen_templates"]:
    for m in metrics:
        table.append({"split": split, "metric": m,
                      "base": base_res[split].get(m), "finetuned": ft_res[split].get(m)})
cmp = pd.DataFrame(table)
display(cmp.pivot(index="metric", columns="split", values=["base", "finetuned"]).round(3))

json.dump({"model": MODEL_ID, "eval_n": EVAL_N, "base": base_res, "finetuned": ft_res},
          open("metrics.json", "w"), indent=2)

ov = cmp[cmp.split == "unseen_templates"].set_index("metric")
ax = ov[["base", "finetuned"]].plot.barh(figsize=(7, 4), color=["#9aa5b1", "#2563eb"])
ax.set_xlim(0, 1); ax.set_title("Unseen error templates: base vs fine-tuned"); plt.tight_layout()
plt.savefig("base_vs_finetuned.png", dpi=150); plt.show()
""")

md("""
Reference point (CPU, from the repo): a TF-IDF + logistic-regression classifier reaches **100%** category accuracy
on seen templates but only **~64%** on unseen ones, and it cannot produce a root cause or fix steps.
""")

md("## Push to the Hugging Face Hub")
code("""
from huggingface_hub import login
try:
    from kaggle_secrets import UserSecretsClient
    login(UserSecretsClient().get_secret("HF_TOKEN"))
except Exception as e:
    print("Add HF_TOKEN in Kaggle secrets, or run login() interactively:", e)

# 1) LoRA adapter (small, a few MB)
model.push_to_hub(HF_REPO + "-lora", commit_message="PipelineDoctor LoRA adapter")
tok.push_to_hub(HF_REPO + "-lora")

# 2) merged full model (easy to use with plain transformers / the demo Space)
merged = model.merge_and_unload()
merged.push_to_hub(HF_REPO, commit_message="PipelineDoctor merged model")
tok.push_to_hub(HF_REPO)
print("https://huggingface.co/" + HF_REPO)
""")

md("## Try it")
code("""
sample_log = '''2026-12-01 06:02:11 Pipeline run 3f2a started by trigger TR_Daily_0600
ERROR Operation on target Copy_Raw_To_Stage failed: ErrorCode=UserErrorInvalidColumnMappingColumnNotFound,
'Column 'delivery_end' specified in column mapping cannot be found in source data.' '''
print(generate(merged, [sample_log], batch_size=1)[0])
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
out = os.path.join(HERE, "pipelinedoctor_finetune.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", out, "cells:", len(cells))
