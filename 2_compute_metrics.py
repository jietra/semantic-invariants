#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    silhouette_score,
)


POSITIVE_VARIANTS = {
    "canonical",
    "passive",
    "recipient_view",
    "paraphrase_1",
    "cleft",
}

NEGATIVE_VARIANTS = {
    "negation",
    "role_swap",
    "recipient_change",
    "object_change",
    "future",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)

            if "embedding" not in row:
                raise ValueError(
                    f"Ligne {line_number}: champ 'embedding' absent"
                )

            row["_embedding"] = np.asarray(
                row["embedding"],
                dtype=np.float64,
            )

            rows.append(row)

    if not rows:
        raise ValueError("Le fichier ne contient aucune entrée")

    dimensions = {row["_embedding"].shape for row in rows}

    if len(dimensions) != 1:
        raise ValueError(
            f"Dimensions d'embedding incompatibles: {dimensions}"
        )

    return rows


def normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x)

    if norm == 0:
        raise ValueError("Zero embedding")

    return x / norm


def cosine_distance(x: np.ndarray, y: np.ndarray) -> float:
    x = normalize(x)
    y = normalize(y)

    similarity = np.clip(np.dot(x, y), -1.0, 1.0)
    return float(1.0 - similarity)


def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.linalg.norm(x - y))


def pairwise_distances(
    X: np.ndarray,
    distance_fn,
) -> np.ndarray:
    n = len(X)
    result = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            value = distance_fn(X[i], X[j])
            result[i, j] = value
            result[j, i] = value

    return result


def upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]

    if n < 2:
        return np.asarray([], dtype=np.float64)

    return matrix[np.triu_indices(n, k=1)]


def safe_mean(values) -> float | None:
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return None

    return float(np.mean(values))


def safe_max(values) -> float | None:
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return None

    return float(np.max(values))


def safe_min(values) -> float | None:
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return None

    return float(np.min(values))


def write_jsonl(path: Path, objects: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for obj in objects:
            f.write(
                json.dumps(
                    obj,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            f.write("\n")


def write_json(path: Path, obj: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            obj,
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")


def calculate_entry_metrics(
    groups: dict[str, list[dict]],
) -> list[dict]:
    results = []

    for semantic_id, rows in groups.items():
        by_variant = {row["variant"]: row for row in rows}

        if "canonical" not in by_variant:
            raise ValueError(
                f"{semantic_id}: variante canonical absente"
            )

        reference = by_variant["canonical"]["_embedding"]

        for row in rows:
            embedding = row["_embedding"]

            result = {
                "semantic_id": semantic_id,
                "variant": row["variant"],
                "polarity": row["polarity"],
                "sentence": row["sentence"],
                "reference": row["reference"],
                "cosine_distance_to_reference":
                    cosine_distance(reference, embedding),
                "cosine_similarity_to_reference":
                    1.0 - cosine_distance(reference, embedding),
                "euclidean_distance_to_reference":
                    euclidean_distance(reference, embedding),
            }

            results.append(result)

    return results


def calculate_orbit_metrics(
    groups: dict[str, list[dict]],
) -> list[dict]:
    results = []

    for semantic_id, rows in groups.items():
        by_variant = {row["variant"]: row for row in rows}

        if "canonical" not in by_variant:
            raise ValueError(
                f"{semantic_id}: variante canonical absente"
            )

        reference = by_variant["canonical"]["_embedding"]

        positives = [
            row for row in rows
            if row["variant"] in POSITIVE_VARIANTS
        ]

        negatives = [
            row for row in rows
            if row["variant"] in NEGATIVE_VARIANTS
        ]

        X_positive = np.stack([
            normalize(row["_embedding"])
            for row in positives
        ])

        positive_matrix = pairwise_distances(
            X_positive,
            cosine_distance,
        )

        positive_pair_distances = upper_triangle_values(
            positive_matrix
        )

        positive_to_reference = [
            cosine_distance(reference, row["_embedding"])
            for row in positives
            if row["variant"] != "canonical"
        ]

        negative_to_reference = [
            cosine_distance(reference, row["_embedding"])
            for row in negatives
        ]

        centroid = normalize(np.mean(X_positive, axis=0))

        distances_to_centroid = [
            cosine_distance(centroid, x)
            for x in X_positive
        ]

        positive_max = safe_max(positive_to_reference)
        negative_min = safe_min(negative_to_reference)

        margin = None
        perfectly_separated = None

        if positive_max is not None and negative_min is not None:
            margin = float(negative_min - positive_max)
            perfectly_separated = bool(margin > 0)

        result = {
            "semantic_id": semantic_id,
            "n_positive": len(positives),
            "n_negative": len(negatives),

            "positive_reference_distance_mean":
                safe_mean(positive_to_reference),

            "positive_reference_distance_max":
                positive_max,

            "negative_reference_distance_mean":
                safe_mean(negative_to_reference),

            "negative_reference_distance_min":
                negative_min,

            "positive_pairwise_distance_mean":
                safe_mean(positive_pair_distances),

            "positive_pairwise_distance_max":
                safe_max(positive_pair_distances),

            "positive_centroid_radius_mean":
                safe_mean(distances_to_centroid),

            "positive_centroid_radius_max":
                safe_max(distances_to_centroid),

            "reference_margin":
                margin,

            "perfect_reference_separation":
                perfectly_separated,
        }

        results.append(result)

    return results


def calculate_global_classification_metrics(
    entry_metrics: list[dict],
) -> dict:
    rows = [
        row for row in entry_metrics
        if row["variant"] != "canonical"
    ]

    # Positive class = semantic break / negative transformation.
    y_true = np.asarray([
        1 if row["polarity"] == "negative" else 0
        for row in rows
    ])

    y_score = np.asarray([
        row["cosine_distance_to_reference"]
        for row in rows
    ])

    return {
        "roc_auc_semantic_break":
            float(roc_auc_score(y_true, y_score)),

        "average_precision_semantic_break":
            float(average_precision_score(y_true, y_score)),

        "positive_distance_mean":
            safe_mean([
                row["cosine_distance_to_reference"]
                for row in rows
                if row["polarity"] == "positive"
            ]),

        "negative_distance_mean":
            safe_mean([
                row["cosine_distance_to_reference"]
                for row in rows
                if row["polarity"] == "negative"
            ]),
    }


def calculate_global_orbit_metrics(
    orbit_metrics: list[dict],
) -> dict:
    margins = [
        row["reference_margin"]
        for row in orbit_metrics
        if row["reference_margin"] is not None
    ]

    separations = [
        row["perfect_reference_separation"]
        for row in orbit_metrics
        if row["perfect_reference_separation"] is not None
    ]

    positive_pairwise_distances = [
        row["positive_pairwise_distance_mean"]
        for row in orbit_metrics
        if row["positive_pairwise_distance_mean"] is not None
    ]

    positive_centroid_radii = [
        row["positive_centroid_radius_mean"]
        for row in orbit_metrics
        if row["positive_centroid_radius_mean"] is not None
    ]

    return {
        "orbit_count": len(orbit_metrics),

        "perfect_reference_separation_rate": (
            float(np.mean(separations))
            if separations
            else None
        ),

        "reference_margin_mean": safe_mean(margins),
        "reference_margin_min": safe_min(margins),

        "positive_pairwise_distance_mean": safe_mean(
            positive_pairwise_distances
        ),

        "positive_centroid_radius_mean": safe_mean(
            positive_centroid_radii
        ),
    }


def calculate_silhouette(
    rows: list[dict],
) -> float | None:
    positive_rows = [
        row for row in rows
        if row["variant"] in POSITIVE_VARIANTS
    ]

    labels = [row["semantic_id"] for row in positive_rows]

    if len(set(labels)) < 2:
        return None

    X = np.stack([
        normalize(row["_embedding"])
        for row in positive_rows
    ])

    # cosine is appropriate for L2-normalized sentence embeddings.
    return float(
        silhouette_score(
            X,
            labels,
            metric="cosine",
        )
    )


def calculate_transformation_metrics(
    groups: dict[str, list[dict]],
) -> dict:
    displacements_by_variant = defaultdict(list)

    for semantic_id, rows in groups.items():
        by_variant = {row["variant"]: row for row in rows}

        if "canonical" not in by_variant:
            continue

        reference = normalize(
            by_variant["canonical"]["_embedding"]
        )

        for variant, row in by_variant.items():
            if variant == "canonical":
                continue

            target = normalize(row["_embedding"])
            displacement = target - reference

            displacements_by_variant[variant].append(
                displacement
            )

    results = {}

    for variant, vectors in displacements_by_variant.items():
        V = np.stack(vectors)

        norms = np.linalg.norm(V, axis=1)
        mean_vector = np.mean(V, axis=0)
        mean_norm = np.linalg.norm(mean_vector)

        valid = norms > 0

        if np.count_nonzero(valid) >= 2:
            directions = V[valid] / norms[valid, None]
            direction_matrix = directions @ directions.T
            pair_values = upper_triangle_values(direction_matrix)
            mean_direction_cosine = safe_mean(pair_values)
        else:
            mean_direction_cosine = None

        # Concentration in [0, 1]:
        # 1 means displacements are strongly aligned,
        # near 0 means they mostly cancel.
        displacement_concentration = (
            float(mean_norm / np.mean(norms))
            if np.mean(norms) > 0
            else None
        )

        results[variant] = {
            "count": len(V),
            "displacement_norm_mean": safe_mean(norms),
            "displacement_norm_std": float(np.std(norms)),
            "mean_displacement_norm": float(mean_norm),
            "displacement_concentration":
                displacement_concentration,
            "mean_pairwise_direction_cosine":
                mean_direction_cosine,
        }

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input",
        type=Path,
        help="JSONL enrichi avec le champ embedding",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("metrics"),
    )

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(args.input)

    groups = defaultdict(list)

    for row in rows:
        groups[row["semantic_id"]].append(row)

    entry_metrics = calculate_entry_metrics(groups)
    orbit_metrics = calculate_orbit_metrics(groups)
    classification_metrics = (
        calculate_global_classification_metrics(entry_metrics)
    )
    global_orbit_metrics = (
        calculate_global_orbit_metrics(orbit_metrics)
    )
    transformation_metrics = (
        calculate_transformation_metrics(groups)
    )
    silhouette = calculate_silhouette(rows)

    global_metrics = {
        **classification_metrics,
        **global_orbit_metrics,
        "positive_orbit_silhouette_cosine": silhouette,
    }

    write_jsonl(
        args.output_dir / "entry_metrics.jsonl",
        entry_metrics,
    )

    write_jsonl(
        args.output_dir / "orbit_metrics.jsonl",
        orbit_metrics,
    )

    write_json(
        args.output_dir / "global_metrics.json",
        global_metrics,
    )

    write_json(
        args.output_dir / "transformation_metrics.json",
        transformation_metrics,
    )

    print(
        json.dumps(
            global_metrics,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()