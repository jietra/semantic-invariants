# Towards More Robust Semantic Representations: From Embedding Vectors to Distributions

*Semantic invariants: an experimental research notebook and a set of open conjectures.*

> **Status:** Exploratory. This repository documents observed embedding behavior, explicit mathematical constructions, and hypotheses that remain to be tested. It does not claim a general improvement in semantic discrimination.

## 1. An uncomfortable observation about sentence embeddings

Consider the proposition:

> *Marie gives a document to Luc.*  
> ("Marie donne un dossier à Luc" in French)

A passive formulation or a recipient-oriented reformulation may preserve the central propositional content (positive transformations). Negation, future tense (`future`), and role exchange (`role_swap`) change the meaning (negative transformations). We would expect positive transformations to result in embeddings closer to the original sentence embedding, while negative ones would be further.

Yet, in my initial experiments with MiniLM and multilingual E5, I observed that two negative transformations, `role_swap` and `future`, remained extremely close to the canonical sentence (cosine distance to the original sentence embedding), sometimes closer than meaning-preserving alternatives.

![Cosine distance to reference by transformation](plots_EN/02_distance_by_variant.png)
![Cosine distance to reference by transformation](plots_e5_EN/02_distance_by_variant.png)

*Figure 1. Cosine distance to the reference sentence by transformation in the supplied experiment. TOP: using MiniLM embedding; BOTTOM: using E5. Blue: meaning-preserving variants (positive transformations); red: meaning-changing variants (negative transformations). `role_swap` and `future` overlap with, or lie below, distances of meaning-preserving forms. The plot does not imply that all transformations are equally difficult to distinguish.*

> NOTE: This is a result of the **tested models and dataset**, not a proof that vectors are intrinsically incapable of representing semantic distinctions.  
> NOTE: results are consistent in French and in English.

This observation is not new and relates to previous research. For instance, difficulties with negation in embeddings have been reported independently ([Cao, 2025](https://arxiv.org/abs/2504.00584)).

Here, the usual representation is a point (sentence embedding):

$$
f_X:\mathcal S\to X,\qquad s\mapsto f_X(s).
$$

But what if the representational object is too poor? Perhaps meaning is better described by the **range of its possible realizations**, rather than one realization alone. This leads to the intuition underlying the following section.

## 2. From one realization to a distribution of realizations

### 2.1 Intuition

One proposition admits multiple realizations:

> Marie gives a document to Luc.  
> Luc is given a document by Marie.  
> Marie hands Luc a document.

Instead of selecting one expression as the representative of the idea, consider the set of equivalent expressions. Conversely, expressing the idea can be thought of as **choosing a realization from that set**. A set records what can be expressed; a probability measure additionally describes how mass is distributed among the possible expressions.

### 2.2 Formalism

For semantic content $C$, candidate equivalent sentences $s_1,\ldots,s_m$, and encoder $f_X$, define

$$
\boxed{\mu_C^X=\sum_{i=1}^m w_i\,\delta_{f_X(s_i)},\quad w_i\ge0,\quad\sum_i w_i=1.}
$$

Here $\delta_x$ is a Dirac point mass. The idea is **not limited to discrete measures**. Finite atomic measures are a convenient starting point because the paraphrases are sampled and can be embedded directly. Later, continuous measures and measures on metric graphs may be relevant.

![Weighted PCA projection of affirmative paraphrases](distributions_EN/identity/weighted_distribution_pca.png)

*Figure 2. A weighted empirical distribution of affirmative paraphrases. Each circle is an embedded realization, with size reflecting its estimated weight; the star marks the source sentence. PCA is for visualization only. This picture shows support and weights, not the full high-dimensional geometry.*

### 2.3 Constructing the weights

Two procedures are explored:

1. **Independent generation:** request one paraphrase at a time. Repeated strings naturally gain empirical frequency.
2. **Generate and judge:** request diverse paraphrases, then score each candidate for strict equivalence, naturalness, and typicality. The current code forms scores proportional to $e_i^2 n_i t_i$, filters candidates below a configurable equivalence threshold, and normalizes.

These weights are **not corpus frequencies**. They depend on the generator, judge, prompts, and sampling protocol. Explicitly requesting diversity also changes the sampling law. This is a constructed experimental measure, not a recovered absolute probability of expression.

### 2.4 Comparing distributions with Wasserstein distance

Distributional representations in Wasserstein spaces are not new ([Frogner, Mirzazadeh & Solomon, 2019](https://arxiv.org/abs/1905.03329)). Here the support is specifically made of **sentential realizations of the same content**.

For this experiment, we use the $W_2$ Wasserstein distance (earth moving distance) i.e., in the discrete case, for $\mu=\sum_i a_i\delta_{x_i}$ and $\nu=\sum_j b_j\delta_{y_j}$:

$$
W_2^2(\mu,\nu)=\min_{\pi\ge0}\sum_{i,j}\pi_{ij}d_X(x_i,y_j)^2,
\quad\sum_j\pi_{ij}=a_i,\quad\sum_i\pi_{ij}=b_j.
$$

The plan $\pi$ records how mass can be matched between realizations, not only a scalar distance.

In an earlier experiment, for simplicity, I constructed **uniform, equal-sized concept measures** from meaning-preserving variants. One descriptive diagnostic compares the nearest other concept to within-concept dispersion:

$$
R(C)=\frac{\min_{D\ne C}W_2(\mu_C,\mu_D)}{\mathrm{Dispersion}(\mu_C)}.
$$

![Local separation ratio](w2_concepts_e5_EN/local_separation_ratio.png)

*Figure 3. Local separation ratios for ten concepts. All displayed values exceed 1 in this dataset, meaning the nearest inter-concept distance exceeds the chosen intra-concept dispersion scale. This is **not** yet a controlled demonstration that weighted distributional representations outperform point embeddings at semantic-change discrimination.*

> **Protocol distinction:** Figure 3 is from the early uniform-measure experiment; Figure 2 is from the later judge-weighted paraphrase experiment. They must not be presented as a direct head-to-head comparison.

### 2.5 Transformed concepts are distributions too

The negation of a concept is not merely a new point: it has its own set of paraphrases and its own measure.

$$
\mu_C\longrightarrow\mu_{\neg C}.
$$

The same applies to future tense, role exchange, and other transformations. Separate PCA plots of affirmative and negative distributions cannot be compared coordinate by coordinate; a **joint PCA** is needed for that visual comparison.

> Note [TODO]: **Central hypothesis, not yet demonstrated:** distributions may improve discrimination between semantic invariance and semantic change. A fair test must compare point embeddings, weighted centroids, uniform measures, and judge-weighted measures on held-out concepts using the same evaluation metrics.

## 3. Transformations as operators on measures

Once concepts are represented as distributions, we can explore transformations acting on these distributions.

For a semantic transformation $\tau$, we consider an operator

$$
T_\tau:\mu_C\longmapsto\mu_{\tau(C)}.
$$

The goal is not merely to compare concepts through distances, but to investigate the algebraic properties of transformations acting on them.

In particular, some transformations may satisfy specific composition laws:

- Identity transformations preserve semantic content.
- Consolidation operators may be idempotent.
- Negation may behave as an involution.
- Specialization operators may restrict a concept.
- Compositions may reveal relations between transformations.

These properties suggest a possible classification of semantic transformations through their algebraic behavior.

> **Conjecture:** Semantic transformations may be characterized not only by their linguistic effects, but also by the algebraic relations they satisfy when acting on distributions.

> Note: The current experiments construct transformed concept distributions independently. They do not yet implement general operators acting directly on arbitrary measures.

### 3.1 Semantic identity and recursive paraphrase closure

A semantic concept may admit many distinct linguistic realizations.

We can therefore consider a transformation `rephrase` that preserves semantic content while changing its linguistic realization.

Let $K(s,ds')$ be a stochastic paraphrase kernel.

Starting from an initial sentence $s$, we define

$$
P_0 = \delta_s,
\qquad
P_{n+1} = P_n K.
$$

Here $P_n$ is a probability distribution over linguistic realizations after $n$ successive paraphrasing steps.

If paraphrasing preserves strict semantic equivalence, the successive distributions remain within the same semantic equivalence class.

However, this does not imply that the distributions themselves remain unchanged.

We may instead conjecture that repeated paraphrasing eventually approaches a stationary distribution:

$$
P_n \longrightarrow P_\star
$$

with

$$
P_\star K = P_\star.
$$

In an embedding space $X$, this convergence could be investigated through

$$
W_2\left(
(f_X)_{\\#}P_n,
(f_X)_{\\#}P_\star
\right)
\longrightarrow 0.
$$

This suggests an operational interpretation of a semantic concept as **a stable distribution** of its possible linguistic realizations. More precisely, semantic identity is defined at the level of equivalence classes, whereas stationarity is a possible property of the probability measure representing such a class. The two notions should not be confused.

Importantly, we do not require

$$
K^n \longrightarrow I.
$$

The paraphrasing process does not need to reproduce the original sentence.

Rather, the semantic identity is preserved while the distribution of realizations may evolve.

> **Open question:** Under which conditions does recursive paraphrasing converge toward a stationary distribution? Is the stationary distribution unique? How does it depend on the generator and its sampling law?

This also suggests a practical algorithm for constructing concept distributions: recursively generate paraphrases and study the evolution of their empirical measure.

### 3.2 Consolidation as an idempotent operator

Suppose that repeated application of a semantic transformation converges toward a stationary distribution.

We may then define a consolidation operator

$$
\mathcal{C(P)} = \lim_{n\to\infty} P K^n,
$$

whenever this limit exists.

The operator maps an initial distribution of linguistic realizations to a stable distribution.

If the limiting distribution is stationary under $K$, then applying consolidation again does not change it:

$$
\boxed{
\mathcal C^2 = \mathcal C.
}
$$

This is the defining algebraic property of an idempotent operator.

The interpretation is suggestive:

- A stable semantic concept may correspond to a fixed point of a consolidation process.

- When this limit exists and defines a stationary measure for every initial distribution in its domain, consolidation acts as an idempotent projection onto the corresponding family of stationary measures.

This does not imply that every paraphrase kernel admits such a limit.

Convergence, uniqueness, and stability remain properties to investigate.

#### Local consolidation

We may also consider a paraphrase transformation restricted to a neighborhood $V$ of the
realization space.

Let $K_V$ denote such a restricted kernel. If it admits a stationary distribution $P_V^\star$,

$$
P_V^\star K_V = P_V^\star,
$$

then $P_V^\star$ may represent a locally stable mode of realization.

Different neighborhoods could potentially correspond to different syntactic, stylistic, or contextual realizations of the same semantic content.

> **Conjecture:** Stable concepts may emerge as fixed points of semantic consolidation operators, possibly at different levels of locality or abstraction.

### 3.3 Concept specialization

Consider several photographs of cats: a black cat, a white cat, a sitting cat, or a standing cat.

All represent instances of the same general concept, yet their embeddings may preserve different properties such as color, posture, or context.

This suggests representing the concept "cat" by a distribution over its possible realizations, rather than by a single embedding vector.

A more specific concept, such as "black cat", could then be obtained by restricting this distribution to realizations satisfying the property "black".

Let $B \subseteq X$ represent this property. We may define

$$
\mu_{\mathrm{black\ cat}} = \mu_{\mathrm{cat}}(\cdot\mid B),
$$

provided $\mu_{\mathrm{cat}}(B)>0$.

Specialization therefore acts as a restriction of the support, followed by renormalization.

This construction is not inherently linguistic. The same semantic space could, in principle, be populated by linguistic, visual, or other perceptual realizations.

Specialization also suggests algebraic properties:

$$
S_B^2=S_B.
$$

For compatible constraints $A$ and $B$:

$$
S_A S_B=S_B S_A.
$$

> **Conjecture:** Concepts may be represented as distributions of possible realizations, while specialization progressively restricts their support according to additional properties.

### 3.4 Negation as an approximate involution

Negation provides another class of semantic transformation. Unlike consolidation or specialization, negation is naturally associated with an involutive structure.

At the level of classical propositional logic,

$$
N^2 = I.
$$

Applying negation twice restores the original truth-conditional content.

However, the corresponding transformation of linguistic realizations need not return to the same distribution.

We can therefore investigate the extent to which this algebraic identity survives in our distributional representation. For generated measures, we can test the relative return defect

$$
\epsilon_N(C)=\frac{W_2(\mu_{N^2(C)},\mu_C)}{W_2(\mu_{N(C)},\mu_C)}
$$

when the denominator is nonzero. Compare it to same-concept resampling noise; also distinguish semantic negation from mechanically adding negative words.

### 3.5 Toward an algebra of semantic transformations

The preceding examples suggest several distinct algebraic classes of semantic operators.

| Transformation | Expected algebraic property |
|---|---|
| Identity | $TI = IT = T$ |
| Consolidation | $\mathcal C^2 = \mathcal C$ |
| Specialization | $S_A^2 = S_A$ |
| Negation | $N^2 = I$ |

These relations are exact only at the appropriate abstract level, or under specific mathematical assumptions.

Their empirical realizations on concept distributions may satisfy them only approximately.

This suggests studying not only the transformations themselves, but also their compositions.

For two transformations $A$ and $B$, one may compare

$$
T_A T_B(\mu_C)
$$

and

$$
T_B T_A(\mu_C).
$$

A finite measure of their non-commutation is

$$
\Delta_{A,B}(C) = W_2\left(T_A T_B(\mu_C), T_B T_A(\mu_C) \right).
$$

The resulting quantity is not a Lie bracket. Related work studies [linguistic loops and geometric invariants](https://arxiv.org/abs/2503.23311).

However, it may provide an empirical starting point for investigating algebraic relations between semantic transformations.

> **Open direction:** Can semantic transformations be organized into an algebra of operators on concept distributions, with identity, involution, idempotence, and composition as experimentally testable properties?

## 4. We only observe projections

Our embedding space is already a model-dependent representation: it is **a projection**. If $P_C$ denotes a hypothetical law over realizations, then

$$
\mu_C^X=(f_X)_{\\#}P_C.
$$

Another encoder produces $\mu_C^{X'}$. We do not need to assume or identify a bijection between the two spaces to compare relational properties calculated separately. Does a unique absolute semantic space exist behind them? This remains an open question. Plato's cave is a useful metaphor for this epistemic limitation, not evidence that a hidden truth-space exists.

Anyhow, we focus here on a representation based on perceptions we can access i.e. the projection accessible to our agent (be it NLP, vision processing...). Hence, **we do not need to know whether an absolute semantic space exists: we only care about the world representation we build from perceived signals**.

The objective is not to construct separate linguistic and visual semantic spaces, but to investigate whether different perceptual modalities can contribute to a common distributional representation of concepts. Such a shared semantic representation need not be an absolute representation of reality. It may simply be the internal space constructed by an agent from its available perceptual modalities.

## 5. Beyond Euclidean semantic spaces

The ground space could be a weighted graph $G=(V,E)$ with graph metric $d_G$ rather than a flat embedding space:

$$
\mu\in\mathcal P_2(V,d_G).
$$

> This resonates with my earlier work, [*A Wasserstein Geometric Framework for Hebbian Plasticity*](https://arxiv.org/abs/2604.16052). There the distributions describe internal memory and synaptic configurations, **not** paraphrases. That framework studies memory plasticity using Wasserstein minimizing movements, metric-graph realizations, and external observable mappings. The connection is conceptual; neither project validates the other.

Perhaps some aspects of intelligence are more naturally described by distributions evolving on structured or changing geometries than by a flat Euclidean geometry. This remains an open conjecture, not a neuroscientific conclusion.

## 6. Reproducing the experiments

The eight scripts are numbered by workflow stage.

| Stage | Script | Purpose |
| --- | --- | --- |
| 1 | `1_embed_dataset.py` | Embed JSONL sentences and save normalized vectors. |
| 2 | `2_compute_metrics.py` | Point-level discrimination and orbit metrics. |
| 3 | `3_visualize_metrics.py` | Plot point-level metrics. |
| 4 | `4_observational_semantics.py` | LLM-based semantic observation profiles. |
| 5 | `5_concept_wasserstein.py` | Uniform equal-size concept measures and inter-concept $W_2$. |
| 6 | `6_compare_w2.py` | Compare aligned inter-concept distance matrices. |
| 7 | `7_sample_paraphrase_distribution.py` | Independently sample paraphrases and count frequencies. |
| 8 | `8_judged_paraphrase_distribution.py` | Generate, judge, weight, and visualize paraphrase measures. |

### Install dependencies

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn scipy sentence-transformers
```

### Start a local LLM server

You may use a simple local LLM service, for instance with `llama.cpp`:

```bash
llama-server \
  -m /path/to/model.gguf \
  --host 127.0.0.1 --port 8080 -ngl 999 -c 4096 -np 8
```

Optional separate judge:

```bash
llama-server -m /path/to/judge.gguf --host 127.0.0.1 --port 8081 -ngl 999 -c 16384
```

### Point embeddings and metrics

```bash
python 1_embed_dataset.py Dataset_JSONL.jsonl Dataset_JSONL_embedd.jsonl
python 2_compute_metrics.py Dataset_JSONL_embedd.jsonl --output-dir metrics
python 3_visualize_metrics.py --metrics-dir metrics --output-dir plots
```

The default encoder in stage 1 is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`. For E5, pass its model identifier explicitly and document the input prefix convention. The dataset needs fields including `sentence`, `semantic_id`, `variant`, `polarity`, and `reference` as appropriate.

### Semantic observations

```bash
python 4_observational_semantics.py Dataset_JSONL.jsonl \
  --url http://127.0.0.1:8080/v1/chat/completions --model local-model
```

### Uniform Wasserstein geometry and cross-encoder comparison

```bash
python 5_concept_wasserstein.py Dataset_JSONL_embedd.jsonl --output-dir w2_concepts
python 6_compare_w2.py w2_concepts/w2_matrix.npy w2_concepts_e5/w2_matrix.npy \
  --name-a MiniLM --name-b E5 --output-dir w2_comparison
```

**Important:** stage 5 assumes equal-size **uniform** measures, using assignment rather than general weighted OT. Its default meaning-preserving variants are `canonical,passive,recipient_view,paraphrase_1,cleft`. It does **not** compute transport between stage-8 weighted distributions. Stage 6 checks shapes and symmetry, but **not concept identity/order**: compare the two `concepts.json` files before interpreting its results.

### Empirical paraphrase sampling

```bash
python 7_sample_paraphrase_distribution.py "Marie donne un dossier à Luc." \
  --samples 50 --parallel 8 --model local-model --output-dir distribution_test
```

### Weighted paraphrase distributions

```bash
python 8_judged_paraphrase_distribution.py "Marie gives a file to Luc." \
  --count 50 --judge-runs 5 --output-dir distributions/identity

python 8_judged_paraphrase_distribution.py "Marie does not give a file to Luc." \
  --count 50 --generation-batch-size 8 --max-generation-batches 30 \
  --judge-runs 5 --output-dir distributions/negation

python 8_judged_paraphrase_distribution.py "Marie will give a file to Luc." \
  --count 50 --judge-runs 5 --output-dir distributions/future

python 8_judged_paraphrase_distribution.py "Luc gives a file to Marie." \
  --count 50 --judge-runs 5 --output-dir distributions/role_swap

python 8_judged_paraphrase_distribution.py "Marie gives a parcel to Luc." \
  --count 50 --judge-runs 5 --output-dir distributions/object_change
```

For a separate judge server add `--judge-url http://127.0.0.1:8081/v1/chat/completions`. The later scripts default to Apple `mps`; use `--device cpu` if needed. Stage 8 saves `generated.json`, `judgments.json`, `embeddings.npy`, `weights.npy`, `buckets.json`, and plots. The full measure is given by `embeddings.npy` **together with** `weights.npy`; buckets are only a compressed diagnostic. Use a **fresh output directory** when changing source sentence or model configuration, because caches may otherwise be reused.

## 7. Limitations and next experiments

1. Evaluate semantic-change discrimination on held-out concepts with identical baselines for points, centroids, uniform measures, and weighted measures.
2. Repeat generation and judging with independent seeds and, where possible, independent models.
3. Implement general weighted OT before interpreting transport plans between stage-8 distributions.
4. Test recursive paraphrase stationarity and double-negation return defects against resampling noise.
5. Repeat with multiple embedding models and a common, aligned set of concepts and transformations.
6. Explore graph-based ground geometries only after the Euclidean experiment is reproducible.

## References

- [Frogner, Mirzazadeh & Solomon, *Learning Embeddings into Entropic Wasserstein Spaces* (2019)](https://arxiv.org/abs/1905.03329).
- [Cao, *Semantic Adapter for Universal Text Embeddings: Diagnosing and Mitigating Negation Blindness to Enhance Universality* (2025)](https://arxiv.org/abs/2504.00584).
- [Corradetti & Marrani, *Linguistic Loops and Geometric Invariants as a Way to Pre-Verbal Thought?* (2025)](https://arxiv.org/abs/2503.23311).
- [Tan, *A Wasserstein Geometric Framework for Hebbian Plasticity* (Tan–HWG, 2026)](https://arxiv.org/abs/2604.16052).

---

**Status:** open-ended research notebook. The stronger semantic interpretations and algebraic properties remain conjectural. Corrections, replications, and counterexamples are welcome.
