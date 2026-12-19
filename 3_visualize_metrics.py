#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


POSITIVE_ORDER = [
    "passive",
    "recipient_view",
    "paraphrase_1",
    "cleft",
]

NEGATIVE_ORDER = [
    "negation",
    "role_swap",
    "recipient_change",
    "object_change",
    "future",
]

VARIANT_ORDER = POSITIVE_ORDER + NEGATIVE_ORDER

COLORS = {
    "positive": "#268bd2",
    "negative": "#dc322f",
}


def load_jsonl(path: Path) -> pd.DataFrame:
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    return pd.DataFrame(rows)


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_figure(
    fig: plt.Figure,
    path: Path,
) -> None:
    fig.tight_layout()
    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Saved: {path}")


def plot_distance_distribution(
    entries: pd.DataFrame,
    output_dir: Path,
) -> None:
    data = entries[
        entries["variant"] != "canonical"
    ].copy()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    sns.histplot(
        data=data,
        x="cosine_distance_to_reference",
        hue="polarity",
        hue_order=["positive", "negative"],
        palette=COLORS,
        stat="density",
        common_norm=False,
        element="step",
        fill=True,
        alpha=0.25,
        bins=30,
        ax=axes[0],
    )

    axes[0].set_title(
        "Distribution of distances to the reference"
    )
    axes[0].set_xlabel("Cosine distance")
    axes[0].set_ylabel("Density")

    sns.boxplot(
        data=data,
        x="polarity",
        y="cosine_distance_to_reference",
        order=["positive", "negative"],
        hue="polarity",
        palette=COLORS,
        legend=False,
        ax=axes[1],
    )

    sns.stripplot(
        data=data.sample(
            min(len(data), 400),
            random_state=0,
        ),
        x="polarity",
        y="cosine_distance_to_reference",
        order=["positive", "negative"],
        color="black",
        alpha=0.20,
        size=2,
        jitter=0.25,
        ax=axes[1],
    )

    axes[1].set_title(
        "Meaning-preserving vs. meaning-changing distances"
    )
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Cosine distance")

    save_figure(
        fig,
        output_dir / "01_distance_distribution.png",
    )


def plot_distances_by_variant(
    entries: pd.DataFrame,
    output_dir: Path,
) -> None:
    data = entries[
        entries["variant"].isin(VARIANT_ORDER)
    ].copy()

    fig, ax = plt.subplots(figsize=(14, 7))

    sns.boxplot(
        data=data,
        x="variant",
        y="cosine_distance_to_reference",
        hue="polarity",
        order=VARIANT_ORDER,
        palette=COLORS,
        dodge=False,
        ax=ax,
    )

    sns.stripplot(
        data=data,
        x="variant",
        y="cosine_distance_to_reference",
        order=VARIANT_ORDER,
        color="black",
        alpha=0.16,
        size=2,
        jitter=0.25,
        ax=ax,
    )

    ax.axvline(
        len(POSITIVE_ORDER) - 0.5,
        color="black",
        linestyle="--",
        linewidth=1,
    )

    ax.text(
        0.01,
        0.98,
        "Meaning-preserving transformations",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )

    ax.text(
        0.99,
        0.98,
        "Meaning-changing transformations",
        transform=ax.transAxes,
        ha="right",
        va="top",
    )

    ax.set_title(
        "Distance to reference by transformation"
    )
    ax.set_xlabel("Transformation")
    ax.set_ylabel("Cosine distance")
    ax.tick_params(axis="x", rotation=35)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles[:2],
            labels[:2],
            title="Class",
        )

    save_figure(
        fig,
        output_dir / "02_distance_by_variant.png",
    )


def plot_orbit_margins(
    orbits: pd.DataFrame,
    output_dir: Path,
) -> None:
    ordered = orbits.sort_values(
        "reference_margin",
        ascending=True,
    ).reset_index(drop=True)

    colors = np.where(
        ordered["reference_margin"] > 0,
        "#2a9d8f",
        "#dc322f",
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    axes[0].bar(
        np.arange(len(ordered)),
        ordered["reference_margin"],
        color=colors,
        width=0.85,
    )

    axes[0].axhline(
        0,
        color="black",
        linewidth=1,
    )

    axes[0].set_title(
        "Separation margin for each orbit"
    )
    axes[0].set_xlabel(
        "Orbits sorted by margin"
    )
    axes[0].set_ylabel(
        "min(changed) - max(preserved)"
    )

    sns.histplot(
        data=orbits,
        x="reference_margin",
        bins=25,
        kde=True,
        color="#6c71c4",
        ax=axes[1],
    )

    axes[1].axvline(
        0,
        color="black",
        linewidth=1,
        linestyle="--",
    )

    axes[1].set_title(
        "Distribution of margins"
    )
    axes[1].set_xlabel(
        "Separation margin"
    )
    axes[1].set_ylabel(
        "Number of orbits"
    )

    save_figure(
        fig,
        output_dir / "03_orbit_margins.png",
    )


def plot_orbit_compactness(
    orbits: pd.DataFrame,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))

    scatter = ax.scatter(
        orbits["positive_pairwise_distance_mean"],
        orbits["positive_centroid_radius_mean"],
        c=orbits["reference_margin"],
        cmap="coolwarm",
        s=42,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.4,
    )

    colorbar = fig.colorbar(
        scatter,
        ax=ax,
    )
    colorbar.set_label(
        "Separation margin"
    )

    ax.set_title(
        "Compactness of meaning-preserving orbits"
    )
    ax.set_xlabel(
        "Mean pairwise distance (preserved)"
    )
    ax.set_ylabel(
        "Mean distance to centroid"
    )

    save_figure(
        fig,
        output_dir / "04_orbit_compactness.png",
    )


def transformation_dataframe(
    transformations: dict,
) -> pd.DataFrame:
    rows = []

    for variant, values in transformations.items():
        row = {"variant": variant}
        row.update(values)
        rows.append(row)

    df = pd.DataFrame(rows)

    order_map = {
        variant: index
        for index, variant in enumerate(VARIANT_ORDER)
    }

    df["_order"] = df["variant"].map(
        lambda value: order_map.get(value, 999)
    )

    return df.sort_values("_order").drop(columns="_order")


def plot_transformation_coherence(
    transformations: pd.DataFrame,
    output_dir: Path,
) -> None:
    data = transformations[
        transformations["variant"].isin(VARIANT_ORDER)
    ].copy()

    data["polarity"] = np.where(
        data["variant"].isin(POSITIVE_ORDER),
        "positive",
        "negative",
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 6),
    )

    sns.barplot(
        data=data,
        x="variant",
        y="displacement_concentration",
        hue="polarity",
        palette=COLORS,
        dodge=False,
        ax=axes[0],
    )

    axes[0].set_ylim(0, 1)
    axes[0].set_title(
        "Displacement concentration"
    )
    axes[0].set_xlabel("Transformation")
    axes[0].set_ylabel(
        "||moyenne Δ|| / moyenne ||Δ||"
    )
    axes[0].tick_params(
        axis="x",
        rotation=35,
    )

    sns.barplot(
        data=data,
        x="variant",
        y="mean_pairwise_direction_cosine",
        hue="polarity",
        palette=COLORS,
        dodge=False,
        ax=axes[1],
    )

    axes[1].axhline(
        0,
        color="black",
        linewidth=1,
    )
    axes[1].set_ylim(-1, 1)
    axes[1].set_title(
        "Mean directional alignment"
    )
    axes[1].set_xlabel("Transformation")
    axes[1].set_ylabel(
        "Mean cosine between directions"
    )
    axes[1].tick_params(
        axis="x",
        rotation=35,
    )

    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(
                handles[:2],
                labels[:2],
                title="Class",
            )

    save_figure(
        fig,
        output_dir / "05_transformation_coherence.png",
    )


def plot_transformation_heatmap(
    transformations: pd.DataFrame,
    output_dir: Path,
) -> None:
    columns = [
        "displacement_norm_mean",
        "displacement_norm_std",
        "mean_displacement_norm",
        "displacement_concentration",
        "mean_pairwise_direction_cosine",
    ]

    available = [
        column
        for column in columns
        if column in transformations.columns
    ]

    matrix = transformations.set_index(
        "variant"
    )[available].copy()

    # Z-score par colonne pour rendre les échelles comparables.
    standard_deviation = matrix.std(
        axis=0,
        ddof=0,
    ).replace(0, 1)

    matrix_z = (
        matrix - matrix.mean(axis=0)
    ) / standard_deviation

    fig, ax = plt.subplots(figsize=(10, 7))

    sns.heatmap(
        matrix_z,
        cmap="vlag",
        center=0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        ax=ax,
    )

    ax.set_title(
        "Standardized transformation profiles"
    )
    ax.set_xlabel("Metric (z-score)")
    ax.set_ylabel("Transformation")

    save_figure(
        fig,
        output_dir / "06_transformation_heatmap.png",
    )


def plot_global_summary(
    global_metrics: dict,
    output_dir: Path,
) -> None:
    selected = {
        "Semantic-break ROC AUC": global_metrics.get(
            "roc_auc_semantic_break"
        ),
        "Average Precision": global_metrics.get(
            "average_precision_semantic_break"
        ),
        "Perfect reference separation": global_metrics.get(
            "perfect_reference_separation_rate"
        ),
        "Preserved-orbit silhouette": global_metrics.get(
            "positive_orbit_silhouette_cosine"
        ),
    }

    selected = {
        key: value
        for key, value in selected.items()
        if value is not None
    }

    labels = list(selected)
    values = list(selected.values())

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.barh(
        labels,
        values,
        color=[
            "#268bd2",
            "#2a9d8f",
            "#6c71c4",
            "#cb4b16",
        ][:len(values)],
    )

    ax.axvline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.set_xlim(
        min(-0.1, min(values) - 0.05),
        1.05,
    )

    ax.set_title(
        "Global metrics summary"
    )
    ax.set_xlabel("Value")

    for bar, value in zip(bars, values):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.3f}",
            va="center",
        )

    save_figure(
        fig,
        output_dir / "07_global_summary.png",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path("metrics"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("plots"),
    )

    args = parser.parse_args()
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    entries = load_jsonl(
        args.metrics_dir / "entry_metrics.jsonl"
    )

    orbits = load_jsonl(
        args.metrics_dir / "orbit_metrics.jsonl"
    )

    global_metrics = load_json(
        args.metrics_dir / "global_metrics.json"
    )

    transformation_metrics = load_json(
        args.metrics_dir / "transformation_metrics.json"
    )

    transformations = transformation_dataframe(
        transformation_metrics
    )

    sns.set_theme(
        context="notebook",
        style="whitegrid",
    )

    plot_distance_distribution(
        entries,
        args.output_dir,
    )

    plot_distances_by_variant(
        entries,
        args.output_dir,
    )

    plot_orbit_margins(
        orbits,
        args.output_dir,
    )

    plot_orbit_compactness(
        orbits,
        args.output_dir,
    )

    plot_transformation_coherence(
        transformations,
        args.output_dir,
    )

    plot_transformation_heatmap(
        transformations,
        args.output_dir,
    )

    plot_global_summary(
        global_metrics,
        args.output_dir,
    )


if __name__ == "__main__":
    main()