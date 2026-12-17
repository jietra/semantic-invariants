#!/usr/bin/env python3

import argparse
import json

from sentence_transformers import SentenceTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input",
        help="JSONL d'entrée, ex: semantic_orbits_100.jsonl",
    )
    parser.add_argument(
        "output",
        help="JSONL de sortie",
    )
    parser.add_argument(
        "--model",
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="Modèle SentenceTransformer",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Ex: cuda, cpu, mps. Auto si non spécifié.",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------
    # Load input
    # ------------------------------------------------------------

    rows = []

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    sentences = [row["sentence"] for row in rows]
    #sentences = [
    #    "query: " + row["sentence"]
    #    for row in rows
    #]

    print(f"{len(sentences)} phrases")
    print(f"Chargement du modèle : {args.model}")

    # ------------------------------------------------------------
    # Sentence embeddings
    # ------------------------------------------------------------

    model = SentenceTransformer(
        args.model,
        device=args.device,
    )

    embeddings = model.encode(
        sentences,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    print(f"Embedding shape : {embeddings.shape}")

    # ------------------------------------------------------------
    # Write enriched JSONL
    # ------------------------------------------------------------

    with open(args.output, "w", encoding="utf-8") as f:
        for row, embedding in zip(rows, embeddings):
            row["embedding"] = embedding.tolist()
            row["embedding_model"] = args.model
            row["embedding_normalized"] = True

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            f.write("\n")

    print(f"Écrit : {args.output}")


if __name__ == "__main__":
    main()