#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr


def load_matrix(path: Path) -> np.ndarray:
    m = np.load(path)

    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"{path}: matrice carrée attendue, obtenu {m.shape}")

    if not np.allclose(m, m.T, atol=1e-8):
        raise ValueError(f"{path}: matrice non symétrique")

    return m.astype(float)


def upper_triangle(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices_from(m, k=1)]


def zscore(x: np.ndarray) -> np.ndarray:
    std = x.std()

    if std == 0:
        raise ValueError("Variance nulle")

    return (x - x.mean()) / std


def nearest_neighbors(m: np.ndarray, k: int):
    result = []

    for i in range(len(m)):
        order = np.argsort(m[i])
        order = [j for j in order if j != i]
        result.append(order[:k])

    return result


def top_k_overlap(nn_a, nn_b):
    scores = []

    for a, b in zip(nn_a, nn_b):
        a = set(a)
        b = set(b)
        scores.append(len(a & b) / len(a))

    return scores


def row_correlations(a: np.ndarray, b: np.ndarray):
    rows = []

    for i in range(len(a)):
        mask = np.arange(len(a)) != i

        s = spearmanr(
            a[i, mask],
            b[i, mask]
        ).statistic

        p = pearsonr(
            a[i, mask],
            b[i, mask]
        ).statistic

        rows.append({
            "index": i,
            "spearman": float(s),
            "pearson": float(p),
        })

    return rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "matrix_a",
        type=Path,
    )

    parser.add_argument(
        "matrix_b",
        type=Path,
    )

    parser.add_argument(
        "--name-a",
        default="Embedding A",
    )

    parser.add_argument(
        "--name-b",
        default="E5",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("w2_comparison"),
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    A = load_matrix(args.matrix_a)
    B = load_matrix(args.matrix_b)

    if A.shape != B.shape:
        raise ValueError(
            f"Dimensions différentes: {A.shape} / {B.shape}"
        )

    n = len(A)

    # --------------------------------------------------------
    # Global comparison
    # --------------------------------------------------------

    x = upper_triangle(A)
    y = upper_triangle(B)

    spearman = spearmanr(x, y)
    pearson = pearsonr(x, y)

    zx = zscore(x)
    zy = zscore(y)

    pearson_z = pearsonr(zx, zy)

    # affine fit B ≈ a*A + b
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept

    ss_res = np.sum((y - fitted) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot

    # --------------------------------------------------------
    # Neighbor structure
    # --------------------------------------------------------

    nn1_a = nearest_neighbors(A, 1)
    nn1_b = nearest_neighbors(B, 1)

    top1_matches = [
        a[0] == b[0]
        for a, b in zip(nn1_a, nn1_b)
    ]

    nn3_a = nearest_neighbors(A, min(3, n - 1))
    nn3_b = nearest_neighbors(B, min(3, n - 1))

    overlap3 = top_k_overlap(nn3_a, nn3_b)

    # --------------------------------------------------------
    # Per-concept geometry
    # --------------------------------------------------------

    row_stats = row_correlations(A, B)

    summary = {
        "n_concepts": n,
        "n_pairwise_distances": len(x),

        "spearman": float(spearman.statistic),
        "spearman_pvalue": float(spearman.pvalue),

        "pearson": float(pearson.statistic),
        "pearson_pvalue": float(pearson.pvalue),

        "pearson_zscore": float(pearson_z.statistic),

        "affine_slope_B_from_A": float(slope),
        "affine_intercept_B_from_A": float(intercept),
        "affine_r2": float(r2),

        "nearest_neighbor_agreement": float(
            np.mean(top1_matches)
        ),

        "top3_overlap_mean": float(
            np.mean(overlap3)
        ),

        "row_spearman_mean": float(
            np.mean([
                r["spearman"]
                for r in row_stats
            ])
        ),

        "row_spearman_min": float(
            np.min([
                r["spearman"]
                for r in row_stats
            ])
        ),

        "row_spearman_max": float(
            np.max([
                r["spearman"]
                for r in row_stats
            ])
        ),
    }

    print(json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    ))

    (
        args.output_dir / "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    (
        args.output_dir / "per_concept.json"
    ).write_text(
        json.dumps(
            row_stats,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Plot 1: raw distances
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        x,
        y,
        alpha=0.75,
    )

    xline = np.linspace(
        x.min(),
        x.max(),
        100,
    )

    ax.plot(
        xline,
        slope * xline + intercept,
        linestyle="--",
        color="black",
        label=f"fit, R²={r2:.3f}",
    )

    ax.set_xlabel(
        f"W2 — {args.name_a}"
    )

    ax.set_ylabel(
        f"W2 — {args.name_b}"
    )

    ax.set_title(
        f"Distances W2 entre concepts\n"
        f"Spearman={spearman.statistic:.3f} | "
        f"Pearson={pearson.statistic:.3f}"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        args.output_dir / "distance_scatter.png",
        dpi=180,
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Plot 2: normalized geometry
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        zx,
        zy,
        alpha=0.75,
    )

    lim = max(
        abs(zx).max(),
        abs(zy).max(),
    )

    ax.plot(
        [-lim, lim],
        [-lim, lim],
        linestyle="--",
        color="black",
    )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)

    ax.set_xlabel(
        f"Distances standardisées — {args.name_a}"
    )

    ax.set_ylabel(
        f"Distances standardisées — {args.name_b}"
    )

    ax.set_title(
        "Comparaison après suppression de l'échelle"
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        args.output_dir / "normalized_scatter.png",
        dpi=180,
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Plot 3: ranks
    # --------------------------------------------------------

    rank_a = np.argsort(np.argsort(x))
    rank_b = np.argsort(np.argsort(y))

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.scatter(
        rank_a,
        rank_b,
        alpha=0.75,
    )

    last = len(x) - 1

    ax.plot(
        [0, last],
        [0, last],
        linestyle="--",
        color="black",
    )

    ax.set_xlabel(
        f"Rang des distances — {args.name_a}"
    )

    ax.set_ylabel(
        f"Rang des distances — {args.name_b}"
    )

    ax.set_title(
        f"Ordre relatif des distances\n"
        f"Spearman={spearman.statistic:.3f}"
    )

    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(
        args.output_dir / "rank_scatter.png",
        dpi=180,
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Plot 4: similarity of each concept's neighborhood profile
    # --------------------------------------------------------

    indices = np.arange(n)

    spearmans = np.array([
        row["spearman"]
        for row in row_stats
    ])

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        indices,
        spearmans,
    )

    ax.axhline(
        0,
        color="black",
        linewidth=1,
    )

    ax.set_ylim(-1, 1)

    ax.set_xlabel("Concept")
    ax.set_ylabel("Spearman")

    ax.set_title(
        "Stabilité du profil de voisinage par concept"
    )

    ax.set_xticks(indices)

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()
    fig.savefig(
        args.output_dir /
        "per_concept_spearman.png",
        dpi=180,
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Plot 5: nearest-neighbor agreement
    # --------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 4))

    colors = [
        "green" if match else "red"
        for match in top1_matches
    ]

    ax.bar(
        indices,
        np.ones(n),
        color=colors,
    )

    ax.set_ylim(0, 1.1)
    ax.set_yticks([])

    ax.set_xlabel("Concept")

    ax.set_title(
        "Accord sur le plus proche voisin "
        f"({sum(top1_matches)}/{n})"
    )

    ax.set_xticks(indices)

    fig.tight_layout()
    fig.savefig(
        args.output_dir /
        "nearest_neighbor_agreement.png",
        dpi=180,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()