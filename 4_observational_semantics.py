#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

QUESTIONS = [
    {'id': 'q01_event_asserted', 'question': 'Is the main event asserted to occur? Answer yes, no, uncertain, or not_applicable.'},
    {'id': 'q02_temporal_region', 'question': 'Is the main tense past, present, future, unspecified, or not_applicable?'},
    {'id': 'q03_event_family', 'question': 'What event family fits best? Answer transfer, communication, perception, movement, state, other, or not_applicable.'},
    {'id': 'q04_participant_count', 'question': 'How many distinct human participants are explicitly named? Answer an integer or unknown.'},
    {'id': 'q05_object_present', 'question': 'Is a transferred or shown object/content explicitly mentioned? Answer yes, no, or unknown.'},
    {'id': 'q06_action', 'question': 'Give the English lemma of the main action, one word, or unknown.'},
    {'id': 'q07_agent', 'question': 'Who initiates the main action? Answer exact name, impersonal, unknown, or not_applicable.'},
    {'id': 'q08_recipient', 'question': 'Who receives or benefits from the action? Answer exact name, unknown, or not_applicable.'},
    {'id': 'q09_theme', 'question': 'What is the main object or theme? Answer a short canonical noun phrase, unknown, or not_applicable.'},
    {'id': 'q10_role_relation', 'question': 'Which role relation is expressed? Answer agent_to_recipient, recipient_from_agent, undirected, or unknown.'},
    {'id': 'q11_recipient_gets_theme', 'question': 'Does the sentence entail that the recipient obtains the theme? Answer yes, no, uncertain, or not_applicable.'},
    {'id': 'q12_agent_loses_control', 'question': 'Does the agent cease to own or control the theme? Answer yes, no, uncertain, or not_applicable.'},
    {'id': 'q13_completed', 'question': 'Is the event presented as completed or actual? Answer yes, no, uncertain, or not_applicable.'},
    {'id': 'q14_volitional', 'question': 'Is the action presented as voluntary? Answer yes, no, uncertain, or not_applicable.'},
    {'id': 'q15_world_change', 'question': 'Does the sentence describe a change in the world? Answer yes, no, uncertain, or not_applicable.'},
    {'id': 'q16_passive_voice', 'question': 'Is the sentence in passive voice? Answer yes, no, or unknown.'},
    {'id': 'q17_focus', 'question': 'Which element is grammatically foregrounded? Answer agent, recipient, theme, event, or unknown.'},
    {'id': 'q18_explicit_negation', 'question': 'Does the sentence explicitly negate the main event? Answer yes, no, or unknown.'},
    {'id': 'q19_same_reference_event', 'question': 'Summarize the event as action(agent,theme,recipient), without adding information, or unknown.'},
    {'id': 'q20_truth_commitment', 'question': 'What truth commitment is expressed? Answer asserted, denied, projected_future, hypothetical, uncertain, or not_applicable.'},
]

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "sentence" not in obj or "semantic_id" not in obj or "variant" not in obj:
                raise ValueError(f"Ligne {lineno}: champs requis absents")
            rows.append(obj)
    return rows


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def normalize_answer(value) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "yes" if value else "no"
    s = str(value).strip().lower()
    s = " ".join(s.split())
    return s.rstrip(".")


def response_schema() -> dict:
    props = {q["id"]: {"type": "string"} for q in QUESTIONS}
    return {
        "type": "object",
        "properties": props,
        "required": [q["id"] for q in QUESTIONS],
        "additionalProperties": False,
    }


def make_prompt(sentence: str) -> list[dict]:
    qtext = "\n".join(f'{q["id"]}: {q["question"]}' for q in QUESTIONS)
    return [
        {
            "role": "system",
            "content": (
                "You are a semantic observation instrument. Analyze only what the sentence "
                "explicitly asserts or directly entails. Do not invent scenarios. "
                "Return a JSON object with exactly the requested keys. "
                "Answers must be short, canonical, lowercase, and without explanation."
            ),
        },
        {
            "role": "user",
            "content": f"SENTENCE:\n{sentence}\n\nQUESTIONS:\n{qtext}",
        },
    ]


def call_llama(url: str, model: str, sentence: str, timeout: float, use_schema: bool) -> dict:
    payload = {
        "model": model,
        "messages": make_prompt(sentence),
        "temperature": 0,
        "seed": 1,
        "max_tokens": 800,
        "stream": False,
    }
    if use_schema:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "semantic_observations",
                "strict": True,
                "schema": response_schema(),
            },
        }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    if isinstance(content, dict):
        return content
    return json.loads(content)


def observe(rows: list[dict], args) -> list[dict]:
    cache = {}
    if args.cache.exists():
        for x in load_jsonl(args.cache):
            cache[x["sentence"]] = x["answers"]

    unique_sentences = list(dict.fromkeys(row["sentence"] for row in rows))
    missing = [s for s in unique_sentences if s not in cache]
    print(f"{len(unique_sentences)} unique sentences, {len(missing)} to observe")

    for idx, sentence in enumerate(missing, 1):
        for attempt in range(args.retries + 1):
            try:
                raw = call_llama(args.url, args.model, sentence, args.timeout, not args.no_schema)
                answers = {q["id"]: normalize_answer(raw.get(q["id"])) for q in QUESTIONS}
                cache[sentence] = answers
                break
            except Exception as exc:
                if attempt >= args.retries:
                    raise RuntimeError(f"Échec pour: {sentence}") from exc
                time.sleep(1.0 * (attempt + 1))
        if idx % 10 == 0 or idx == len(missing):
            print(f"Observed {idx}/{len(missing)}")
        if idx % 25 == 0:
            dump_jsonl(args.cache, [{"sentence": s, "answers": a} for s, a in cache.items()])

    dump_jsonl(args.cache, [{"sentence": s, "answers": a} for s, a in cache.items()])
    out = []
    for row in rows:
        enriched = dict(row)
        enriched["observations"] = cache[row["sentence"]]
        out.append(enriched)
    return out


def profile(row: dict, k: int) -> tuple[str, ...]:
    ids = [q["id"] for q in QUESTIONS[:k]]
    return tuple(row["observations"][qid] for qid in ids)


def evaluate(rows: list[dict], ks: list[int]) -> tuple[list[dict], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["semantic_id"]].append(row)

    summary = []
    details = []
    for k in ks:
        tp = fp = tn = fn = 0
        distinct_profiles = set()
        for semantic_id, items in groups.items():
            canonical = next((x for x in items if x["variant"] == "canonical"), None)
            if canonical is None:
                raise ValueError(f"{semantic_id}: canonical absent")
            p0 = profile(canonical, k)
            distinct_profiles.add(p0)
            for row in items:
                if row["variant"] == "canonical":
                    continue
                equivalent_pred = profile(row, k) == p0
                equivalent_true = row["polarity"] == "positive"
                if equivalent_true and equivalent_pred:
                    tp += 1
                elif equivalent_true and not equivalent_pred:
                    fn += 1
                elif not equivalent_true and equivalent_pred:
                    fp += 1
                else:
                    tn += 1
                details.append({
                    "k": k,
                    "semantic_id": semantic_id,
                    "variant": row["variant"],
                    "polarity": row["polarity"],
                    "equivalent_pred": equivalent_pred,
                    "first_difference": next((
                        q["id"] for q in QUESTIONS[:k]
                        if row["observations"][q["id"]] != canonical["observations"][q["id"]]
                    ), None),
                })
        positives = tp + fn
        negatives = tn + fp
        fdr = fn / positives if positives else math.nan  # positive pair falsely split
        fer = fp / negatives if negatives else math.nan  # negative pair falsely merged
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        summary.append({
            "question_count": k,
            "true_equivalent": tp,
            "false_distinction": fn,
            "true_distinct": tn,
            "false_equivalence": fp,
            "false_distinction_rate": fdr,
            "false_equivalence_rate": fer,
            "accuracy": accuracy,
            "distinct_canonical_profiles": len(distinct_profiles),
        })
    return summary, details


def plot(summary: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt
    ks = [x["question_count"] for x in summary]
    fer = [x["false_equivalence_rate"] for x in summary]
    fdr = [x["false_distinction_rate"] for x in summary]
    acc = [x["accuracy"] for x in summary]
    profiles = [x["distinct_canonical_profiles"] for x in summary]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(ks, fer, marker="o", label="False equivalence")
    axes[0].plot(ks, fdr, marker="o", label="False distinction")
    axes[0].plot(ks, acc, marker="o", label="Accuracy")
    axes[0].set_xlabel("Number of questions")
    axes[0].set_ylabel("Rate")
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_xticks(ks)
    axes[0].set_title("Observational resolution")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(ks, profiles, marker="o")
    axes[1].set_xlabel("Number of questions")
    axes[1].set_ylabel("Distinct canonical profiles")
    axes[1].set_xticks(ks)
    axes[1].set_title("Refinement of empirical quotient")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path, help="JSONL du dataset")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    p.add_argument("--model", default="local-model")
    p.add_argument("--output-dir", type=Path, default=Path("observational_results"))
    p.add_argument("--cache", type=Path, default=Path("observation_cache.jsonl"))
    p.add_argument("--sets", default="5,10,15,20")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--no-schema", action="store_true", help="Désactive response_format=json_schema")
    args = p.parse_args()

    ks = [int(x) for x in args.sets.split(",") if x.strip()]
    if not ks or min(ks) < 1 or max(ks) > len(QUESTIONS):
        raise ValueError(f"--sets doit rester entre 1 et {len(QUESTIONS)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(args.input)
    observed = observe(rows, args)
    summary, details = evaluate(observed, ks)

    dump_jsonl(args.output_dir / "observed_sentences.jsonl", observed)
    dump_jsonl(args.output_dir / "pair_results.jsonl", details)
    (args.output_dir / "progression.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    plot(summary, args.output_dir / "progression.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
