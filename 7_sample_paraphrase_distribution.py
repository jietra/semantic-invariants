#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import random
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

_thread_local = threading.local()


def normalize_text(text: str) -> str:
    return " ".join(text.strip().split()).rstrip()


def prompt_messages(sentence: str) -> list[dict]:
    return [
        {
            "role": "system",
            "content": (
                "Tu génères une seule paraphrase française. Elle doit conserver strictement "
                "le même contenu propositionnel, les mêmes participants, rôles, objet, polarité "
                "et temporalité. Varie librement lexique et syntaxe. Ne donne ni commentaire, "
                "ni liste, ni guillemets. Réponds uniquement en JSON."
            ),
        },
        {
            "role": "user",
            "content": f"Phrase source : {sentence}",
        },
    ]


def call_llama(url: str, model: str, sentence: str, seed: int, timeout: float,
               temperature: float, top_p: float, min_p: float) -> str:
    payload = {
        "model": model,
        "messages": prompt_messages(sentence),
        "temperature": temperature,
        "top_p": top_p,
        "min_p": min_p,
        "seed": seed,
        "max_tokens": 120,
        "stream": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "one_paraphrase",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"paraphrase": {"type": "string"}},
                    "required": ["paraphrase"],
                    "additionalProperties": False,
                },
            },
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    obj = content if isinstance(content, dict) else json.loads(content)
    text = normalize_text(obj["paraphrase"])
    if not text:
        raise ValueError("Paraphrase vide")
    return text


def generate_one(args_tuple):
    (idx, sentence, url, model, base_seed, timeout, retries,
     temperature, top_p, min_p) = args_tuple
    seed = base_seed + idx * 104729
    last = None
    for attempt in range(retries + 1):
        try:
            text = call_llama(url, model, sentence, seed + attempt, timeout,
                              temperature, top_p, min_p)
            return {"sample_id": idx, "seed": seed + attempt, "text": text}
        except Exception as exc:
            last = exc
            time.sleep(0.5 * (attempt + 1))
    return {"sample_id": idx, "seed": seed, "error": repr(last)}


def load_existing(path: Path) -> dict[int, dict]:
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[int(row["sample_id"])] = row
    return out


def append_jsonl(path: Path, row: dict, lock: threading.Lock) -> None:
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def cluster_embeddings(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    # X is normalized, so cosine distance is appropriate.
    return DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit_predict(X)


def weighted_atoms(texts: list[str], embeddings: np.ndarray):
    by_text: dict[str, list[int]] = {}
    for i, text in enumerate(texts):
        by_text.setdefault(text, []).append(i)
    atoms = []
    for text, ids in by_text.items():
        atoms.append({
            "text": text,
            "count": len(ids),
            "weight": len(ids) / len(texts),
            "embedding": embeddings[ids].mean(axis=0).tolist(),
        })
    atoms.sort(key=lambda x: (-x["count"], x["text"]))
    return atoms


def save_visualizations(outdir: Path, texts: list[str], X: np.ndarray,
                        labels: np.ndarray, source_embedding: np.ndarray) -> None:
    pca = PCA(n_components=2, random_state=0)
    Z = pca.fit_transform(np.vstack([source_embedding[None, :], X]))
    source_z, sample_z = Z[0], Z[1:]

    counts = Counter(texts)
    multiplicity = np.array([counts[t] for t in texts], dtype=float)
    sizes = 12 + 16 * np.sqrt(multiplicity)

    fig, ax = plt.subplots(figsize=(10, 7))
    unique_labels = sorted(set(labels))
    cmap = plt.get_cmap("tab20")
    for pos, lab in enumerate(unique_labels):
        mask = labels == lab
        color = "#999999" if lab == -1 else cmap(pos % 20)
        name = "bruit" if lab == -1 else f"bucket {lab}"
        ax.scatter(sample_z[mask, 0], sample_z[mask, 1], s=sizes[mask],
                   alpha=0.48, color=color, label=name)
    ax.scatter([source_z[0]], [source_z[1]], marker="*", s=260,
               color="black", label="phrase source", zorder=10)
    ax.set_title("Distribution empirique des paraphrases (projection PCA)")
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    if len(unique_labels) <= 12:
        ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / "distribution_pca.png", dpi=200)
    plt.close(fig)

    # Frequency plot for exact strings.
    top = counts.most_common(25)
    fig, ax = plt.subplots(figsize=(11, 7))
    names = [t[:75] + ("…" if len(t) > 75 else "") for t, _ in reversed(top)]
    vals = [c for _, c in reversed(top)]
    ax.barh(names, vals)
    ax.set_xlabel("Nombre d'occurrences")
    ax.set_title("25 formulations exactes les plus fréquentes")
    fig.tight_layout()
    fig.savefig(outdir / "exact_frequencies.png", dpi=200)
    plt.close(fig)

    # Cumulative mass of exact strings.
    sorted_counts = np.array(sorted(counts.values(), reverse=True), dtype=float)
    cum = np.cumsum(sorted_counts) / sorted_counts.sum()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(cum) + 1), cum)
    ax.axhline(0.8, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Nombre de formulations exactes distinctes")
    ax.set_ylabel("Masse cumulée")
    ax.set_title("Concentration de la distribution empirique")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(outdir / "cumulative_mass.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sentence")
    p.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    p.add_argument("--model", default="local-model")
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--min-p", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=20260305)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--embedding-model", default="intfloat/multilingual-e5-base")
    p.add_argument("--device", default="mps")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--bucket-eps", type=float, default=0.035,
                   help="Seuil DBSCAN en distance cosinus; à considérer comme exploratoire")
    p.add_argument("--bucket-min-samples", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args()

    slug = hashlib.sha1(args.sentence.encode("utf-8")).hexdigest()[:10]
    outdir = args.output_dir or Path(f"paraphrase_distribution_{slug}")
    outdir.mkdir(parents=True, exist_ok=True)
    raw_path = outdir / "samples.jsonl"

    existing = load_existing(raw_path)
    todo = [i for i in range(args.samples) if i not in existing or "error" in existing[i]]
    print(f"{len(existing)} échantillons en cache, {len(todo)} à générer")

    lock = threading.Lock()
    jobs = [
        (i, args.sentence, args.url, args.model, args.seed, args.timeout,
         args.retries, args.temperature, args.top_p, args.min_p)
        for i in todo
    ]
    completed = 0
    if jobs:
        with cf.ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = [executor.submit(generate_one, job) for job in jobs]
            for future in cf.as_completed(futures):
                row = future.result()
                existing[int(row["sample_id"])] = row
                append_jsonl(raw_path, row, lock)
                completed += 1
                if completed % 25 == 0 or completed == len(jobs):
                    ok = sum("text" in r for r in existing.values())
                    print(f"Générés {completed}/{len(jobs)}; succès cumulés: {ok}")

    rows = [existing[i] for i in sorted(existing) if i < args.samples and "text" in existing[i]]
    if not rows:
        raise RuntimeError("Aucune génération valide")
    texts = [normalize_text(r["text"]) for r in rows]

    print(f"Encodage de {len(texts)} paraphrases avec {args.embedding_model}")
    encoder = SentenceTransformer(args.embedding_model, device=args.device)
    prefixed = ["query: " + t for t in texts]
    X = encoder.encode(prefixed, batch_size=args.batch_size, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    source_embedding = encoder.encode(["query: " + args.sentence],
                                      normalize_embeddings=True,
                                      convert_to_numpy=True)[0]

    labels = cluster_embeddings(X, args.bucket_eps, args.bucket_min_samples)
    atoms = weighted_atoms(texts, X)

    buckets = []
    for lab in sorted(set(labels)):
        ids = np.where(labels == lab)[0]
        representatives = Counter(texts[i] for i in ids).most_common(5)
        buckets.append({
            "bucket": int(lab),
            "count": int(len(ids)),
            "weight": float(len(ids) / len(texts)),
            "centroid": X[ids].mean(axis=0).tolist(),
            "examples": [{"text": t, "count": c} for t, c in representatives],
        })
    buckets.sort(key=lambda x: -x["count"])

    np.save(outdir / "embeddings.npy", X)
    np.save(outdir / "source_embedding.npy", source_embedding)
    np.save(outdir / "bucket_labels.npy", labels)
    (outdir / "exact_atoms.json").write_text(
        json.dumps(atoms, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (outdir / "buckets.json").write_text(
        json.dumps(buckets, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary = {
        "source": args.sentence,
        "requested_samples": args.samples,
        "valid_samples": len(texts),
        "unique_exact_strings": len(set(texts)),
        "exact_duplicate_rate": 1 - len(set(texts)) / len(texts),
        "embedding_model": args.embedding_model,
        "bucket_eps_cosine": args.bucket_eps,
        "bucket_count_excluding_noise": len({x for x in labels if x != -1}),
        "noise_fraction": float(np.mean(labels == -1)),
        "generation": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "min_p": args.min_p,
            "parallel": args.parallel,
        },
    }
    (outdir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    save_visualizations(outdir, texts, X, labels, source_embedding)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Résultats: {outdir}")


if __name__ == "__main__":
    main()
