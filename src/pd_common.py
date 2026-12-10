"""
Shared prompt, parsing and evaluation helpers for PipelineDoctor.
Used by the Kaggle notebook (embedded), the evaluation script and the Gradio app.
"""
import json
import re
from collections import Counter

CATEGORIES = [
    "AUTH_FAILURE", "PERMISSION_DENIED", "SCHEMA_DRIFT", "DATA_TYPE_MISMATCH",
    "CONSTRAINT_VIOLATION", "SOURCE_NOT_FOUND", "TIMEOUT", "RESOURCE_EXHAUSTED",
    "NETWORK_CONNECTIVITY", "UPSTREAM_DEPENDENCY", "SYNTAX_COMPILATION",
    "CONCURRENCY_LOCK", "THROTTLING",
]
PLATFORMS = ["adf", "dbt", "snowflake", "kafka", "spark", "airflow"]

SYSTEM_PROMPT = (
    "You are PipelineDoctor, an expert data-platform support engineer. "
    "Given a failed data pipeline log, diagnose it and reply with ONLY a JSON object with keys: "
    '"category" (one of: ' + ", ".join(CATEGORIES) + "), "
    '"platform" (one of: ' + ", ".join(PLATFORMS) + "), "
    '"severity" (low|medium|high), "retryable" (true|false), '
    '"root_cause" (one sentence naming the specific object, column, file or host involved), '
    '"fix_steps" (list of 2-4 short actionable steps).'
)

MAX_LOG_CHARS = 1800


def build_messages(log, target_json=None, examples=None):
    """Chat messages for one example. `examples` = optional few-shot [(log, json_str), ...]."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex_log, ex_json in (examples or []):
        msgs.append({"role": "user", "content": "Pipeline log:\n" + ex_log[:MAX_LOG_CHARS]})
        msgs.append({"role": "assistant", "content": ex_json})
    msgs.append({"role": "user", "content": "Pipeline log:\n" + log[:MAX_LOG_CHARS]})
    if target_json is not None:
        msgs.append({"role": "assistant", "content": target_json})
    return msgs


def parse_json(text):
    """Extract the first JSON object from model output. Returns dict or None."""
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


_TOK = re.compile(r"[a-z0-9_\.\-/@:]+")


def _tokens(s):
    return _TOK.findall(str(s).lower())


def token_f1(pred, gold):
    p, g = _tokens(pred), _tokens(gold)
    if not p or not g:
        return 0.0
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def entity_recall(pred_cause, log, gold_cause):
    """Share of 'specific' tokens (identifiers with _ . digits etc.) in the gold root cause
    that also appear in the predicted root cause. Measures whether the model names the
    actual table/column/file/host rather than giving a generic answer."""
    gold_ents = {t for t in _tokens(gold_cause)
                 if (any(c.isdigit() for c in t) or "_" in t or "." in t or "-" in t) and t in log.lower()}
    if not gold_ents:
        return None
    pred_toks = set(_tokens(pred_cause))
    return sum(1 for t in gold_ents if t in pred_toks) / len(gold_ents)


def score_one(pred_text, gold):
    """gold: dict row from the dataset. Returns per-example metric dict."""
    p = parse_json(pred_text)
    out = {"valid_json": p is not None}
    p = p or {}
    out["category_ok"] = p.get("category") == gold["category"]
    out["platform_ok"] = str(p.get("platform", "")).lower() == gold["platform"]
    out["severity_ok"] = str(p.get("severity", "")).lower() == gold["severity"]
    out["retryable_ok"] = p.get("retryable") == gold["retryable"]
    out["root_cause_f1"] = token_f1(p.get("root_cause", ""), gold["root_cause"])
    out["entity_recall"] = entity_recall(p.get("root_cause", ""), gold["log"], gold["root_cause"])
    steps = p.get("fix_steps")
    out["has_fix_steps"] = isinstance(steps, list) and 1 <= len(steps) <= 6
    return out


def aggregate(rows):
    """rows: list of score_one dicts (optionally with 'seen' key). Returns summary dict."""
    def summ(rs):
        if not rs:
            return {}
        ents = [r["entity_recall"] for r in rs if r["entity_recall"] is not None]
        return {
            "n": len(rs),
            "valid_json": round(sum(r["valid_json"] for r in rs) / len(rs), 4),
            "category_acc": round(sum(r["category_ok"] for r in rs) / len(rs), 4),
            "platform_acc": round(sum(r["platform_ok"] for r in rs) / len(rs), 4),
            "severity_acc": round(sum(r["severity_ok"] for r in rs) / len(rs), 4),
            "retryable_acc": round(sum(r["retryable_ok"] for r in rs) / len(rs), 4),
            "root_cause_token_f1": round(sum(r["root_cause_f1"] for r in rs) / len(rs), 4),
            "entity_recall": round(sum(ents) / len(ents), 4) if ents else None,
            "has_fix_steps": round(sum(r["has_fix_steps"] for r in rs) / len(rs), 4),
        }
    res = {"overall": summ(rows)}
    if rows and "seen" in rows[0]:
        res["seen_templates"] = summ([r for r in rows if r["seen"]])
        res["unseen_templates"] = summ([r for r in rows if not r["seen"]])
    return res


def stratified_sample(rows, n, seed=0):
    """Pick n test rows balanced over (category, seen/unseen)."""
    import random
    rng = random.Random(seed)
    buckets = {}
    for r in rows:
        buckets.setdefault((r["category"], r.get("template_seen_in_train", True)), []).append(r)
    for b in buckets.values():
        rng.shuffle(b)
    out, i = [], 0
    keys = sorted(buckets)
    while len(out) < min(n, len(rows)):
        k = keys[i % len(keys)]
        if buckets[k]:
            out.append(buckets[k].pop())
        i += 1
        if all(not b for b in buckets.values()):
            break
    rng.shuffle(out)
    return out
