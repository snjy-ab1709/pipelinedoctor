"""
Slow adaptation loop: merge corrections exported from the PipelineDoctor Space
(feedback.jsonl) into the training set for the next fine-tuning round.

Corrections are up-weighted (repeated) because they are rare, real mistakes.

Usage:
    python merge_feedback.py --train output/train.jsonl --feedback feedback.jsonl \
        --out output_v2/train.jsonl --repeat 3
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--feedback", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args()

    train = [json.loads(l) for l in open(a.train, encoding="utf-8")]
    fb = [json.loads(l) for l in open(a.feedback, encoding="utf-8") if l.strip()]
    added = 0
    for i, r in enumerate(fb):
        t = json.loads(r["target_json"])
        row = {"id": f"fb-{i:05d}", "template_id": "feedback", "log": r["log"], **t,
               "target_json": r["target_json"], "template_seen_in_train": True}
        train += [row] * a.repeat
        added += 1
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"added {added} corrections x{a.repeat} -> {len(train)} rows in {a.out}")


if __name__ == "__main__":
    main()
