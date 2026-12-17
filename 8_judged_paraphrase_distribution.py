#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA


# -----------------------------
# Utilities
# -----------------------------

def clean_text(value: Any) -> str:
    text = " ".join(str(value).strip().split())
    return text.strip('"“”').rstrip()


def atomic_json_write(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def extract_json(text: str) -> Any:
    """Parse direct JSON or JSON inside a markdown fence / surrounding prose."""
    text = text.strip()
    if not text:
        raise ValueError("Réponse vide")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.I | re.S)
    if fenced:
        return json.loads(fenced.group(1))

    starts = [p for p in (text.find("{"), text.find("[")) if p >= 0]
    if not starts:
        raise ValueError("Aucun objet JSON détecté")

    start = min(starts)
    decoder = json.JSONDecoder()
    obj, _ = decoder.raw_decode(text[start:])
    return obj


def chat_json(
    *,
    url: str,
    model: str,
    messages: list[dict],
    temperature: float,
    seed: int,
    max_tokens: int,
    timeout: float,
    retries: int,
) -> Any:
    """
    Calls llama.cpp's OpenAI-compatible endpoint.

    Uses json_object instead of a strict JSON schema because llama.cpp versions
    differ in their accepted json_schema envelope. The result is validated in
    Python, which makes the script robust across server versions.
    """
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "seed": seed + attempt,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }

        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                envelope = json.loads(response.read().decode("utf-8"))

            choice = envelope["choices"][0]
            content = choice["message"]["content"]
            if isinstance(content, (dict, list)):
                return content
            return extract_json(content)

        except Exception as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1.0 + attempt)

    raise RuntimeError(
        f"Échec après {retries + 1} essais: {last_error!r}"
    ) from last_error


# -----------------------------
# Generation
# -----------------------------

def parse_paraphrases(obj: Any) -> list[str]:
    if isinstance(obj, dict):
        candidates = (
            obj.get("paraphrases")
            or obj.get("items")
            or obj.get("sentences")
            or obj.get("outputs")
        )
    elif isinstance(obj, list):
        candidates = obj
    else:
        candidates = None

    if not isinstance(candidates, list):
        raise ValueError(
            f"Format de génération non reconnu: {type(obj).__name__}"
        )

    result: list[str] = []
    for item in candidates:
        if isinstance(item, str):
            text = clean_text(item)
        elif isinstance(item, dict):
            text = clean_text(
                item.get("text")
                or item.get("paraphrase")
                or item.get("sentence")
                or ""
            )
        else:
            text = ""

        if text:
            result.append(text)

    return result


def generate_batch(args, count: int, batch_id: int, avoid: list[str]) -> list[str]:
    avoid_text = ""
    if avoid:
        examples = avoid[-args.avoid_limit :]
        avoid_text = (
            "\n\nNe reproduis pas exactement les formulations déjà obtenues "
            "ci-dessous. Tu peux conserver une structure proche si nécessaire, "
            "mais chaque chaîne doit être différente :\n- "
            + "\n- ".join(examples)
        )

    messages = [
        {
            "role": "system",
            "content": (
                "Tu produis des paraphrases françaises strictes. Chaque phrase "
                "doit conserver exactement le même contenu propositionnel, les "
                "mêmes participants et rôles, le même objet, la même polarité et "
                "la même temporalité. Varie la syntaxe, la voix, la focalisation "
                "et le lexique sans ajouter ni retirer d'information. Réponds "
                "uniquement avec un objet JSON de la forme "
                '{"paraphrases":["...","..."]}.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Phrase source : {args.sentence}\n\n"
                f"Génère exactement {count} paraphrases strictes, grammaticales "
                f"et distinctes.{avoid_text}"
            ),
        },
    ]

    obj = chat_json(
        url=args.generator_url,
        model=args.generator_model,
        messages=messages,
        temperature=args.generator_temperature,
        seed=args.seed + 1009 * batch_id,
        max_tokens=args.generator_max_tokens,
        timeout=args.timeout,
        retries=args.retries,
    )
    return parse_paraphrases(obj)


def get_or_generate_paraphrases(args) -> list[str]:
    cache = args.output_dir / "generated.json"

    # Reprendre depuis le cache s'il existe
    collected = []
    seen = set()

    if cache.exists() and not args.regenerate:
        try:
            payload = json.loads(
                cache.read_text(encoding="utf-8")
            )

            cached = [
                clean_text(x)
                for x in payload.get("paraphrases", [])
            ]

            for text in cached:
                if text and text not in seen:
                    seen.add(text)
                    collected.append(text)

            print(
                f"Reprise depuis le cache : "
                f"{len(collected)}/{args.count}"
            )

            if len(collected) >= args.count:
                return collected[:args.count]

        except Exception as exc:
            print(
                f"Cache illisible, ignoré : {exc!r}"
            )

    consecutive_failures = 0

    # On autorise davantage de batches que nécessaire
    # justement parce que certains peuvent échouer.
    for batch_id in range(args.max_generation_batches):

        if len(collected) >= args.count:
            break

        need = args.count - len(collected)

        # Les derniers batches deviennent plus petits.
        batch_count = min(
            args.generation_batch_size,
            need
        )

        print(
            f"\nGénération {batch_id + 1}: "
            f"demande de {batch_count} paraphrases "
            f"({len(collected)}/{args.count} obtenues)"
        )

        try:
            batch = generate_batch(
                args,
                batch_count,
                batch_id,
                collected,
            )

        except Exception as exc:
            consecutive_failures += 1

            print(
                f"  Batch ignoré après échec : {exc}"
            )

            # On ne perd pas le travail déjà fait.
            atomic_json_write(
                cache,
                {
                    "source": args.sentence,
                    "paraphrases": collected,
                },
            )

            # Après plusieurs échecs consécutifs,
            # on réduit automatiquement la taille
            # des futurs batches.
            if consecutive_failures >= 2:
                args.generation_batch_size = max(
                    2,
                    args.generation_batch_size // 2,
                )

                print(
                    "  Réduction automatique de "
                    f"generation_batch_size à "
                    f"{args.generation_batch_size}"
                )

                consecutive_failures = 0

            continue

        consecutive_failures = 0

        new_count = 0

        for text in batch:
            text = clean_text(text)

            if not text:
                continue

            if text not in seen:
                seen.add(text)
                collected.append(text)
                new_count += 1

            if len(collected) >= args.count:
                break

        print(
            f"  {new_count} nouvelles, "
            f"{len(collected)}/{args.count} uniques"
        )

        # Checkpoint après CHAQUE batch valide.
        atomic_json_write(
            cache,
            {
                "source": args.sentence,
                "paraphrases": collected,
            },
        )

    if not collected:
        raise RuntimeError(
            "Aucune paraphrase valide générée."
        )

    if len(collected) < args.count:
        print(
            "\nATTENTION : objectif non atteint. "
            f"{len(collected)}/{args.count} "
            "paraphrases uniques obtenues."
        )

    else:
        print(
            f"\nObjectif atteint : "
            f"{len(collected)}/{args.count}"
        )

    collected = collected[:args.count]

    atomic_json_write(
        cache,
        {
            "source": args.sentence,
            "paraphrases": collected,
        },
    )

    return collected


# -----------------------------
# Judging
# -----------------------------

def clamp_score(value: Any) -> float:
    score = float(value)
    if not math.isfinite(score):
        raise ValueError("Score non fini")
    return min(1.0, max(0.0, score))


def score_item(item: Any) -> dict[str, float] | None:
    if not isinstance(item, dict):
        return None

    aliases = {
        "equivalence": ("equivalence", "equivalent", "semantic_equivalence"),
        "naturalness": ("naturalness", "natural", "fluency"),
        "typicality": ("typicality", "typical", "frequency", "plausibility"),
    }

    result: dict[str, float] = {}
    for target, keys in aliases.items():
        value = next((item[k] for k in keys if k in item), None)
        if value is None:
            return None
        result[target] = clamp_score(value)

    return result


def parse_judgments(obj: Any, n: int) -> dict[int, dict[str, float]]:
    """Accepts every format observed during the debugging session."""
    parsed: dict[int, dict[str, float]] = {}

    # Format A: {"0": {...}, "1": {...}}
    if isinstance(obj, dict):
        numeric_keys = []
        for key in obj:
            try:
                numeric_keys.append((int(key), key))
            except (TypeError, ValueError):
                pass
        if numeric_keys:
            for idx, key in numeric_keys:
                score = score_item(obj[key])
                if score is not None:
                    parsed[idx] = score

    # Format B: {"scores":[{"id":0,...}, ...]}
    if not parsed and isinstance(obj, dict) and isinstance(obj.get("scores"), list):
        for position, item in enumerate(obj["scores"]):
            if not isinstance(item, dict):
                continue
            idx = int(item.get("id", position))
            score = score_item(item)
            if score is not None:
                parsed[idx] = score

    # Format C: three parallel arrays
    required_arrays = ("equivalence", "naturalness", "typicality")
    if (
        not parsed
        and isinstance(obj, dict)
        and all(isinstance(obj.get(k), list) for k in required_arrays)
    ):
        lengths = [len(obj[k]) for k in required_arrays]
        if all(length == n for length in lengths):
            for idx in range(n):
                parsed[idx] = {
                    k: clamp_score(obj[k][idx]) for k in required_arrays
                }

    # Format D: plain list of score objects
    if not parsed and isinstance(obj, list):
        for position, item in enumerate(obj):
            if not isinstance(item, dict):
                continue
            idx = int(item.get("id", position))
            score = score_item(item)
            if score is not None:
                parsed[idx] = score

    expected = set(range(n))
    received = set(parsed)
    if received != expected:
        raise ValueError(
            "Jugement incomplet. "
            f"IDs attendus={sorted(expected)}, reçus={sorted(received)}. "
            f"Réponse={json.dumps(obj, ensure_ascii=False)[:1500]}"
        )

    return parsed


def judge_batch(args, texts: list[str], run: int, batch_id: int) -> dict[int, dict[str, float]]:
    displayed = "\n".join(f"[{i}] {text}" for i, text in enumerate(texts))
    messages = [
        {
            "role": "system",
            "content": (
                "Tu es un modèle de décision qui évalue des paraphrases françaises. "
                "Pour chaque ID, retourne equivalence, naturalness et typicality, "
                "chacun entre 0 et 1. equivalence mesure la conservation stricte du "
                "contenu propositionnel. naturalness mesure le naturel grammatical. "
                "typicality mesure la plausibilité relative qu'une personne choisisse "
                "cette formulation pour exprimer exactement ce contenu. Réponds "
                "uniquement en JSON, idéalement sous la forme "
                '{"0":{"equivalence":1.0,"naturalness":0.9,"typicality":0.8}}.'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Phrase source : {args.sentence}\n\n"
                f"Candidates :\n{displayed}"
            ),
        },
    ]

    last_error: Exception | None = None
    for local_attempt in range(args.retries + 1):
        try:
            obj = chat_json(
                url=args.judge_url,
                model=args.judge_model,
                messages=messages,
                temperature=args.judge_temperature,
                seed=(
                    args.seed
                    + 104729 * (run + 1)
                    + 1009 * batch_id
                    + local_attempt
                ),
                max_tokens=args.judge_max_tokens,
                timeout=args.timeout,
                retries=0,
            )
            return parse_judgments(obj, len(texts))
        except Exception as exc:
            last_error = exc
            if local_attempt < args.retries:
                time.sleep(1.0 + local_attempt)

    raise RuntimeError(
        f"Échec du jugement run={run}, batch={batch_id}: {last_error!r}"
    ) from last_error


def get_or_compute_judgments(args, paraphrases: list[str]) -> list[list[dict[str, float]]]:
    cache = args.output_dir / "judgment_runs.json"
    runs: list[list[dict[str, float]]] = []

    if cache.exists() and not args.rejudge:
        payload = json.loads(cache.read_text(encoding="utf-8"))
        for cached_run in payload.get("runs", []):
            if len(cached_run) == len(paraphrases):
                runs.append(cached_run)
        if runs:
            print(f"Réutilisation de {len(runs)} jugements en cache")

    while len(runs) < args.judge_runs:
        run = len(runs)
        print(f"Jugement {run + 1}/{args.judge_runs}")

        rng = random.Random(args.seed + 7919 * run)
        order = list(range(len(paraphrases)))
        rng.shuffle(order)
        run_result: list[dict[str, float] | None] = [None] * len(paraphrases)

        for batch_id, start in enumerate(
            range(0, len(order), args.judge_batch_size)
        ):
            original_ids = order[start : start + args.judge_batch_size]
            texts = [paraphrases[i] for i in original_ids]
            local = judge_batch(args, texts, run, batch_id)

            for local_id, original_id in enumerate(original_ids):
                run_result[original_id] = local[local_id]

            print(
                f"  batch {batch_id + 1}/"
                f"{math.ceil(len(order) / args.judge_batch_size)} ok"
            )

        if any(item is None for item in run_result):
            raise RuntimeError("Jugement global incomplet malgré les validations")

        runs.append(run_result)  # type: ignore[arg-type]
        atomic_json_write(
            cache,
            {
                "source": args.sentence,
                "paraphrases": paraphrases,
                "runs": runs,
            },
        )

    return runs[: args.judge_runs]


def aggregate_judgments(args, paraphrases: list[str], runs: list[list[dict[str, float]]]):
    records = []
    raw_weights = []

    for idx, text in enumerate(paraphrases):
        observations = [run[idx] for run in runs]
        means = {
            key: float(np.mean([obs[key] for obs in observations]))
            for key in ("equivalence", "naturalness", "typicality")
        }
        stds = {
            key: (
                float(np.std([obs[key] for obs in observations], ddof=1))
                if len(observations) > 1
                else 0.0
            )
            for key in means
        }

        raw = (
            max(means["equivalence"], 1e-12) ** args.eq_power
            * max(means["naturalness"], 1e-12) ** args.nat_power
            * max(means["typicality"], 1e-12) ** args.typ_power
        )
        if means["equivalence"] < args.min_equivalence:
            raw = 0.0

        raw_weights.append(raw)
        records.append(
            {
                "id": idx,
                "text": text,
                "mean": means,
                "std": stds,
                "raw_score": raw,
                "judgments": observations,
            }
        )

    weights = np.asarray(raw_weights, dtype=np.float64)
    if weights.sum() <= 0:
        raise RuntimeError(
            "Tous les poids sont nuls. Abaisse --min-equivalence ou inspecte le juge."
        )
    weights /= weights.sum()

    for record, weight in zip(records, weights):
        record["weight"] = float(weight)

    return records, weights


# -----------------------------
# Embedding, clustering, plots
# -----------------------------

def embed(args, paraphrases: list[str]):
    print(f"Encodage avec {args.embedding_model}")
    encoder = SentenceTransformer(args.embedding_model, device=args.device)
    X = encoder.encode(
        ["query: " + text for text in paraphrases],
        batch_size=args.batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    source_x = encoder.encode(
        ["query: " + args.sentence],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]
    return X, source_x


def cluster(X: np.ndarray, weights: np.ndarray, texts: list[str], args):
    labels = DBSCAN(
        eps=args.bucket_eps,
        min_samples=args.bucket_min_samples,
        metric="cosine",
    ).fit_predict(X)

    buckets = []
    for label in sorted(set(labels)):
        ids = np.where(labels == label)[0]
        mass = float(weights[ids].sum())
        local_weights = weights[ids]
        if local_weights.sum() > 0:
            centroid = np.average(X[ids], axis=0, weights=local_weights)
        else:
            centroid = X[ids].mean(axis=0)

        top_ids = sorted(ids, key=lambda i: weights[i], reverse=True)[:5]
        buckets.append(
            {
                "bucket": int(label),
                "count": int(len(ids)),
                "mass": mass,
                "centroid": centroid.tolist(),
                "examples": [
                    {
                        "id": int(i),
                        "text": texts[i],
                        "weight": float(weights[i]),
                    }
                    for i in top_ids
                ],
            }
        )

    buckets.sort(key=lambda item: -item["mass"])
    return labels, buckets


def make_plots(
    output_dir: Path,
    texts: list[str],
    X: np.ndarray,
    source_x: np.ndarray,
    weights: np.ndarray,
    labels: np.ndarray,
    records: list[dict],
):
    pca = PCA(n_components=2, random_state=0)
    projected = pca.fit_transform(np.vstack([source_x[None, :], X]))
    source_2d = projected[0]
    points = projected[1:]

    fig, ax = plt.subplots(figsize=(11, 8))
    cmap = plt.get_cmap("tab20")
    unique_labels = sorted(set(labels))
    for position, label in enumerate(unique_labels):
        mask = labels == label
        color = "#888888" if label == -1 else cmap(position % 20)
        ax.scatter(
            points[mask, 0],
            points[mask, 1],
            s=35 + 2200 * weights[mask],
            alpha=0.68,
            color=color,
            label="bruit" if label == -1 else f"bucket {label}",
        )
    ax.scatter(
        [source_2d[0]],
        [source_2d[1]],
        marker="*",
        s=300,
        color="black",
        label="phrase source",
        zorder=10,
    )
    ax.set_title("Distribution pondérée des paraphrases (projection PCA)")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.2)
    if len(unique_labels) <= 15:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "weighted_distribution_pca.png", dpi=200)
    plt.close(fig)

    order = np.argsort(weights)[::-1]
    top = order[: min(25, len(order))][::-1]
    names = [
        texts[i][:85] + ("…" if len(texts[i]) > 85 else "")
        for i in top
    ]
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(names, [weights[i] for i in top])
    ax.set_xlabel("Poids normalisé")
    ax.set_title("Paraphrases les plus pondérées")
    fig.tight_layout()
    fig.savefig(output_dir / "weighted_paraphrases.png", dpi=200)
    plt.close(fig)

    typicality_means = np.array([r["mean"]["typicality"] for r in records])
    typicality_stds = np.array([r["std"]["typicality"] for r in records])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.errorbar(
        np.arange(len(records)),
        typicality_means,
        yerr=typicality_stds,
        fmt="o",
        alpha=0.75,
        capsize=2,
    )
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("ID de paraphrase")
    ax.set_ylabel("Typicalité moyenne ± écart-type")
    ax.set_title("Stabilité du modèle de décision")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "judge_stability.png", dpi=200)
    plt.close(fig)

    cumulative = np.cumsum(np.sort(weights)[::-1])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative)
    ax.axhline(0.8, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Nombre de paraphrases")
    ax.set_ylabel("Masse cumulée")
    ax.set_title("Concentration de la mesure pondérée")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "weighted_cumulative_mass.png", dpi=200)
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Génère, juge, pondère et visualise une distribution de paraphrases."
    )
    parser.add_argument("sentence")
    parser.add_argument("--count", type=int, default=50)

    parser.add_argument(
        "--generator-url",
        default="http://127.0.0.1:8080/v1/chat/completions",
    )
    parser.add_argument("--generator-model", default="local-model")
    parser.add_argument(
        "--judge-url",
        default="http://127.0.0.1:8080/v1/chat/completions",
    )
    parser.add_argument("--judge-model", default="local-model")

    parser.add_argument("--generation-batch-size", type=int, default=10)
    parser.add_argument("--max-generation-batches", type=int, default=12)
    parser.add_argument("--avoid-limit", type=int, default=25)
    parser.add_argument("--judge-batch-size", type=int, default=8)
    parser.add_argument("--judge-runs", type=int, default=5)

    parser.add_argument("--generator-temperature", type=float, default=0.85)
    parser.add_argument("--judge-temperature", type=float, default=0.10)
    parser.add_argument("--generator-max-tokens", type=int, default=1800)
    parser.add_argument("--judge-max-tokens", type=int, default=1400)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261205)

    parser.add_argument(
        "--embedding-model",
        default="intfloat/multilingual-e5-base",
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--bucket-eps", type=float, default=0.035)
    parser.add_argument("--bucket-min-samples", type=int, default=2)

    parser.add_argument("--min-equivalence", type=float, default=0.75)
    parser.add_argument("--eq-power", type=float, default=2.0)
    parser.add_argument("--nat-power", type=float, default=1.0)
    parser.add_argument("--typ-power", type=float, default=1.0)

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("judged_paraphrase_distribution"),
    )
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--rejudge", action="store_true")
    args = parser.parse_args()

    if args.count < 2:
        parser.error("--count doit être >= 2")
    if args.judge_runs < 1:
        parser.error("--judge-runs doit être >= 1")
    if args.generation_batch_size < 1 or args.judge_batch_size < 1:
        parser.error("Les tailles de batch doivent être >= 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    paraphrases = get_or_generate_paraphrases(args)
    runs = get_or_compute_judgments(args, paraphrases)
    records, weights = aggregate_judgments(args, paraphrases, runs)
    atomic_json_write(args.output_dir / "judgments.json", records)

    X, source_x = embed(args, paraphrases)
    np.save(args.output_dir / "embeddings.npy", X)
    np.save(args.output_dir / "weights.npy", weights)
    np.save(args.output_dir / "source_embedding.npy", source_x)

    labels, buckets = cluster(X, weights, paraphrases, args)
    np.save(args.output_dir / "bucket_labels.npy", labels)
    atomic_json_write(args.output_dir / "buckets.json", buckets)

    entropy = float(-np.sum(weights[weights > 0] * np.log(weights[weights > 0])))
    summary = {
        "source": args.sentence,
        "paraphrase_count": len(paraphrases),
        "judge_runs": len(runs),
        "effective_support_exp_entropy": float(math.exp(entropy)),
        "max_weight": float(weights.max()),
        "min_positive_weight": float(weights[weights > 0].min()),
        "zero_weight_count": int(np.sum(weights == 0)),
        "bucket_count_excluding_noise": len({int(x) for x in labels if x != -1}),
        "noise_mass": float(weights[labels == -1].sum()),
        "embedding_model": args.embedding_model,
        "weight_formula": (
            f"equivalence^{args.eq_power} * naturalness^{args.nat_power} * "
            f"typicality^{args.typ_power}; poids nul si equivalence < "
            f"{args.min_equivalence}; normalisation finale"
        ),
    }
    atomic_json_write(args.output_dir / "summary.json", summary)

    make_plots(
        args.output_dir,
        paraphrases,
        X,
        source_x,
        weights,
        labels,
        records,
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Résultats: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
