#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open('r', encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ('semantic_id', 'variant', 'sentence', 'embedding'):
                if key not in row:
                    raise ValueError(f'Ligne {lineno}: champ {key!r} absent')
            row['_x'] = np.asarray(row['embedding'], dtype=np.float64)
            rows.append(row)
    if not rows:
        raise ValueError('Dataset vide')
    dims = {r['_x'].shape for r in rows}
    if len(dims) != 1:
        raise ValueError(f'Dimensions incompatibles: {dims}')
    return rows


def normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError('Embedding nul')
    return X / norms


def concept_key(row: dict, mode: str) -> str:
    if mode == 'semantic_id':
        return row['semantic_id']
    if mode == 'reference':
        return row.get('reference', row['sentence'])
    raise ValueError(mode)


def build_concepts(rows: list[dict], group_by: str, include_variants: set[str]) -> dict[str, dict]:
    groups = defaultdict(list)
    for row in rows:
        if row['variant'] in include_variants:
            groups[concept_key(row, group_by)].append(row)

    concepts = {}
    for key, items in groups.items():
        # One realization per variant. Duplicates of the same sentence do not get extra mass.
        by_variant = {}
        for r in items:
            by_variant[r['variant']] = r
        items = [by_variant[v] for v in sorted(by_variant)]
        X = np.stack([r['_x'] for r in items])
        concepts[key] = {
            'key': key,
            'semantic_ids': sorted({r['semantic_id'] for r in items}),
            'reference': items[0].get('reference'),
            'variants': [r['variant'] for r in items],
            'sentences': [r['sentence'] for r in items],
            'X': X,
        }
    return concepts


def ground_cost(X: np.ndarray, Y: np.ndarray, metric: str) -> np.ndarray:
    if metric == 'euclidean':
        return cdist(X, Y, metric='euclidean') ** 2
    if metric == 'cosine':
        Xn = normalize_rows(X)
        Yn = normalize_rows(Y)
        # Treat cosine distance as the squared ground distance for this experimental geometry.
        return cdist(Xn, Yn, metric='cosine')
    raise ValueError(metric)


def w2_uniform_equal(X: np.ndarray, Y: np.ndarray, metric: str) -> tuple[float, list[tuple[int,int,float]]]:
    if len(X) != len(Y):
        raise ValueError('Cette implémentation exacte suppose le même nombre de réalisations par concept')
    C = ground_cost(X, Y, metric)
    ii, jj = linear_sum_assignment(C)
    mean_cost = float(C[ii, jj].mean())
    return math.sqrt(max(mean_cost, 0.0)), [(int(i), int(j), float(C[i,j])) for i,j in zip(ii,jj)]


def within_dispersion(X: np.ndarray, metric: str) -> float:
    if len(X) < 2:
        return 0.0
    C = ground_cost(X, X, metric)
    vals = C[np.triu_indices(len(X), k=1)]
    return float(np.sqrt(np.mean(vals)))


def save_matrix_csv(path: Path, keys: list[str], M: np.ndarray) -> None:
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['concept'] + keys)
        for key, row in zip(keys, M):
            w.writerow([key] + [f'{x:.10g}' for x in row])


def plot_outputs(outdir: Path, keys: list[str], M: np.ndarray, dispersions: dict[str,float]) -> None:
    import matplotlib.pyplot as plt
    tri = M[np.triu_indices(len(keys), k=1)]

    fig, ax = plt.subplots(figsize=(7,5))
    ax.hist(tri, bins=min(30, max(5, len(tri)//3)))
    ax.set_xlabel('Distance W2 inter-concepts')
    ax.set_ylabel('Nombre de paires')
    ax.set_title('Distribution des distances entre concepts')
    fig.tight_layout(); fig.savefig(outdir/'w2_histogram.png', dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,7))
    im = ax.imshow(M, cmap='viridis')
    ax.set_title('Matrice W2 entre concepts')
    ax.set_xlabel('Concept'); ax.set_ylabel('Concept')
    if len(keys) <= 30:
        ax.set_xticks(range(len(keys)), keys, rotation=90, fontsize=7)
        ax.set_yticks(range(len(keys)), keys, fontsize=7)
    fig.colorbar(im, ax=ax, label='W2')
    fig.tight_layout(); fig.savefig(outdir/'w2_matrix.png', dpi=180); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8,4.5))
    vals = [dispersions[k] for k in keys]
    ax.bar(range(len(keys)), vals)
    ax.set_xlabel('Concept'); ax.set_ylabel('Dispersion intra-concept')
    ax.set_title('Dispersion des réalisations de chaque concept')
    if len(keys) <= 30:
        ax.set_xticks(range(len(keys)), keys, rotation=90, fontsize=7)
    fig.tight_layout(); fig.savefig(outdir/'within_concept_dispersion.png', dpi=180); plt.close(fig)

    # Ratio nearest inter-concept / within dispersion: crude local separation indicator.
    ratios=[]
    for i,k in enumerate(keys):
        others=np.delete(M[i], i)
        nearest=float(np.min(others)) if len(others) else math.nan
        den=dispersions[k]
        ratios.append(nearest/den if den > 0 else math.inf)
    fig, ax = plt.subplots(figsize=(8,4.5))
    ax.bar(range(len(keys)), ratios)
    ax.axhline(1.0, color='black', linestyle='--', linewidth=1)
    ax.set_ylabel('W2 voisin le + proche / dispersion intra')
    ax.set_title('Séparation locale des concepts')
    if len(keys) <= 30:
        ax.set_xticks(range(len(keys)), keys, rotation=90, fontsize=7)
    fig.tight_layout(); fig.savefig(outdir/'local_separation_ratio.png', dpi=180); plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('input', type=Path, help='JSONL avec champ embedding')
    p.add_argument('--output-dir', type=Path, default=Path('w2_concepts'))
    p.add_argument('--ground-metric', choices=['euclidean','cosine'], default='euclidean')
    p.add_argument('--group-by', choices=['semantic_id','reference'], default='reference',
                   help='reference déduplique les semantic_id qui ont la même phrase canonique')
    p.add_argument('--variants', default='canonical,passive,recipient_view,paraphrase_1,cleft')
    args=p.parse_args()
    variants={x.strip() for x in args.variants.split(',') if x.strip()}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows=load_jsonl(args.input)
    concepts=build_concepts(rows,args.group_by,variants)
    keys=sorted(concepts)
    if len(keys)<2:
        raise ValueError('Il faut au moins deux concepts')
    sizes={len(concepts[k]['X']) for k in keys}
    if len(sizes)!=1:
        raise ValueError(f'Nombre de réalisations différent selon les concepts: {sizes}')

    n=len(keys); M=np.zeros((n,n),dtype=np.float64)
    pair_rows=[]
    plans=[]
    for i in range(n):
        Xi=concepts[keys[i]]['X']
        for j in range(i+1,n):
            Xj=concepts[keys[j]]['X']
            d,plan=w2_uniform_equal(Xi,Xj,args.ground_metric)
            M[i,j]=M[j,i]=d
            pair_rows.append({'concept_a':keys[i],'concept_b':keys[j],'w2':d})
            plans.append({'concept_a':keys[i],'concept_b':keys[j],'w2':d,'matching':plan})

    dispersions={k:within_dispersion(concepts[k]['X'],args.ground_metric) for k in keys}
    nearest=[]
    for i,k in enumerate(keys):
        js=[j for j in range(n) if j!=i]
        j=min(js,key=lambda z:M[i,z])
        nearest.append({'concept':k,'nearest':keys[j],'w2':float(M[i,j]),'within_dispersion':dispersions[k]})

    metadata=[]
    for k in keys:
        c=concepts[k]
        metadata.append({x:v for x,v in c.items() if x!='X'} | {'within_dispersion':dispersions[k]})

    save_matrix_csv(args.output_dir/'w2_matrix.csv',keys,M)
    for name,obj in [('concepts.json',metadata),('pairs.json',pair_rows),('nearest_neighbors.json',nearest),('transport_matchings.json',plans)]:
        (args.output_dir/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    np.save(args.output_dir/'w2_matrix.npy',M)
    plot_outputs(args.output_dir,keys,M,dispersions)

    tri=M[np.triu_indices(n,k=1)]
    summary={
        'concept_count':n,
        'realizations_per_concept':next(iter(sizes)),
        'ground_metric':args.ground_metric,
        'group_by':args.group_by,
        'w2_min':float(np.min(tri)),
        'w2_mean':float(np.mean(tri)),
        'w2_median':float(np.median(tri)),
        'w2_max':float(np.max(tri)),
        'within_dispersion_mean':float(np.mean(list(dispersions.values()))),
    }
    (args.output_dir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
