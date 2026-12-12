"""
PipelineDoctor - Hugging Face Space (Gradio)

Adaptive loop:
  1. The fine-tuned model diagnoses a pipeline log and reports a confidence score.
  2. If the answer is wrong, the engineer saves a correction.
  3. Corrections go into a "case memory". For the next log, the most similar past
     corrections are retrieved (TF-IDF cosine) and given to the model as few-shot
     examples -> the model adapts immediately, with no retraining.
  4. Exported corrections are merged into the training set for the next fine-tune
     (data/merge_feedback.py) -> slow, permanent adaptation.

Env vars:
  MODEL_ID  - HF model repo (default below)
  MOCK=1    - run without a model (UI testing)
"""
import json
import math
import os
import threading
import time

import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pd_common import CATEGORIES, PLATFORMS, build_messages, parse_json

MODEL_ID = os.environ.get("MODEL_ID", "Snjy1728/pipelinedoctor-qwen2.5-1.5b")
MOCK = os.environ.get("MOCK") == "1"
MEMORY_DIR = "/data" if os.path.isdir("/data") and os.access("/data", os.W_OK) else "."
MEMORY_PATH = os.path.join(MEMORY_DIR, "feedback.jsonl")
SIM_THRESHOLD = 0.35
MAX_SHOTS = 2
LOW_CONFIDENCE = 0.80

# ---------------------------------------------------------------- model
# On Hugging Face, free accounts get ZeroGPU Spaces: a GPU is attached only while a
# function decorated with @spaces.GPU runs. Outside HF (or in MOCK mode) the decorator
# is a no-op and the model runs on CPU/GPU as available.
try:
    import spaces
    ON_ZEROGPU = True
    gpu = spaces.GPU(duration=60)
except ImportError:
    ON_ZEROGPU = False
    def gpu(fn):
        return fn

tok = model = None
if not MOCK:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    use_cuda = ON_ZEROGPU or torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16 if use_cuda else torch.float32)
    model.to("cuda" if use_cuda else "cpu").eval()


@gpu
def run_model(log, shots):
    """Returns (raw_text, confidence in [0,1])."""
    if MOCK:
        return json.dumps({"category": "SCHEMA_DRIFT", "platform": "adf", "severity": "high",
                           "retryable": False, "root_cause": "Mock answer for UI testing.",
                           "fix_steps": ["Step one", "Step two"]}), 0.62
    import torch
    prompt = tok.apply_chat_template(build_messages(log, examples=shots), tokenize=False,
                                     add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=320, do_sample=False, output_scores=True,
                             return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    new_ids = out.sequences[0, enc["input_ids"].shape[1]:]
    # confidence = geometric-mean probability of the generated tokens
    logps = [torch.log_softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, new_ids)]
    conf = math.exp(sum(logps) / max(len(logps), 1))
    return tok.decode(new_ids, skip_special_tokens=True), conf


# ---------------------------------------------------------------- case memory
_lock = threading.Lock()


def load_memory():
    if not os.path.exists(MEMORY_PATH):
        return []
    with open(MEMORY_PATH, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def retrieve(log, memory):
    if not memory:
        return []
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit([m["log"] for m in memory] + [log])
    sims = cosine_similarity(vec.transform([log]), vec.transform([m["log"] for m in memory]))[0]
    ranked = sorted(zip(sims, memory), key=lambda x: -x[0])
    return [(round(float(s), 2), m) for s, m in ranked[:MAX_SHOTS] if s >= SIM_THRESHOLD]


# ---------------------------------------------------------------- UI logic
SEV_ICON = {"high": "🔴", "medium": "🟠", "low": "🟢"}


def render(d, conf, hits):
    if not d:
        return "⚠️ The model did not return valid JSON. Please save a correction below."
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(d.get("fix_steps", []), 1))
    conf_txt = f"{conf:.0%}" + (" — **low, please review**" if conf < LOW_CONFIDENCE else "")
    adapt = (f"\n\n🧠 *Adapted using {len(hits)} similar past correction(s) "
             f"(similarity {', '.join(str(s) for s, _ in hits)})*") if hits else ""
    return (f"### {SEV_ICON.get(str(d.get('severity')).lower(), '⚪')} {d.get('category', '?')}  ·  "
            f"`{d.get('platform', '?')}`\n"
            f"**Root cause:** {d.get('root_cause', '-')}\n\n"
            f"**Retry likely to help:** {'yes' if d.get('retryable') else 'no'}  ·  "
            f"**Severity:** {d.get('severity', '-')}  ·  **Confidence:** {conf_txt}\n\n"
            f"**Fix steps**\n{steps}{adapt}")


def diagnose(log):
    if not log or not log.strip():
        return "Paste a pipeline error log first.", "", None, *[gr.update()] * 5
    t0 = time.time()
    hits = retrieve(log, load_memory())
    shots = [(m["log"], m["target_json"]) for _, m in hits]
    raw, conf = run_model(log, shots)
    d = parse_json(raw)
    card = render(d, conf, hits) + f"\n\n<sub>{time.time() - t0:.1f}s</sub>"
    d = d or {}
    return (card, raw, d,
            gr.update(value=d.get("category") if d.get("category") in CATEGORIES else None),
            gr.update(value=d.get("platform") if d.get("platform") in PLATFORMS else None),
            gr.update(value=d.get("root_cause", "")),
            gr.update(value="\n".join(d.get("fix_steps", []))),
            gr.update(value=bool(d.get("retryable", False))))


def save_correction(log, pred, category, platform, root_cause, fixes, retryable, severity):
    if not log or not category or not root_cause:
        return "Need the log, a category and a root cause to save.", memory_stats()
    target = {"category": category, "platform": platform or (pred or {}).get("platform", ""),
              "severity": severity, "retryable": bool(retryable), "root_cause": root_cause.strip(),
              "fix_steps": [s.strip() for s in fixes.splitlines() if s.strip()]}
    rec = {"log": log, "target_json": json.dumps(target, ensure_ascii=False),
           "model_prediction": pred, "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with _lock, open(MEMORY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return "✅ Saved. Similar logs will now use this correction.", memory_stats()


def memory_stats():
    mem = load_memory()
    return f"Case memory: **{len(mem)}** correction(s)"


def export_memory():
    return MEMORY_PATH if os.path.exists(MEMORY_PATH) else None


EXAMPLES = [
    "2026-12-01 06:02:11 Pipeline run 3f2a started by trigger TR_Daily_0600\n"
    "ERROR Operation on target Copy_Raw_To_Stage failed: ErrorCode=UserErrorInvalidColumnMappingColumnNotFound,"
    "'Column 'delivery_end' specified in column mapping cannot be found in source data.'",
    "Running with dbt=1.8.7\nDatabase Error in model fct_trades (models/marts/fct_trades.sql)\n"
    "  000630 (57014): Statement reached its statement or warehouse timeout of 3600 second(s) and was canceled.",
    "[2026-11-30 02:14:09,551] [risk_positions.load_stage_trades] ERROR - requests.exceptions.HTTPError: "
    "429 Client Error: Too Many Requests for url: https://api.vendor-feed.com/v2/prices?page=41",
    "org.apache.kafka.common.errors.TopicAuthorizationException: Not authorized to access topics: [positions.cdc]",
    "100132 (P0000): Duplicate row detected during DML action\nRow Values: [554120, \"trade_id\", ...] "
    "MERGE INTO FCT_POSITIONS",
]

with gr.Blocks(title="PipelineDoctor") as demo:
    gr.Markdown("# 🩺 PipelineDoctor\nPaste a failed **ADF / dbt / Snowflake / Kafka / Spark / Airflow** log "
                "and get a root cause and fix steps. Correct it when it's wrong — it adapts instantly.")
    pred_state = gr.State()
    with gr.Row():
        with gr.Column(scale=5):
            log_in = gr.Textbox(label="Pipeline error log", lines=12, placeholder="Paste the error log here...")
            btn = gr.Button("Diagnose", variant="primary")
            gr.Examples(EXAMPLES, inputs=log_in)
        with gr.Column(scale=5):
            card = gr.Markdown()
            with gr.Accordion("Raw model output (JSON)", open=False):
                raw_out = gr.Code(language="json")
    with gr.Accordion("✏️ Wrong? Teach PipelineDoctor", open=False):
        with gr.Row():
            c_cat = gr.Dropdown(CATEGORIES, label="Correct category")
            c_plat = gr.Dropdown(PLATFORMS, label="Platform")
            c_sev = gr.Dropdown(["low", "medium", "high"], value="medium", label="Severity")
            c_retry = gr.Checkbox(label="Retryable")
        c_cause = gr.Textbox(label="Correct root cause", lines=2)
        c_fix = gr.Textbox(label="Fix steps (one per line)", lines=4)
        with gr.Row():
            save_btn = gr.Button("Save correction")
            export_btn = gr.Button("Export corrections (.jsonl)")
        status = gr.Markdown()
        stats = gr.Markdown(memory_stats())
        file_out = gr.File(label="feedback.jsonl")

    btn.click(diagnose, log_in, [card, raw_out, pred_state, c_cat, c_plat, c_cause, c_fix, c_retry])
    save_btn.click(save_correction, [log_in, pred_state, c_cat, c_plat, c_cause, c_fix, c_retry, c_sev],
                   [status, stats])
    export_btn.click(export_memory, None, file_out)

if __name__ == "__main__":
    demo.launch()
