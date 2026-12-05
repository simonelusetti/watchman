---
slug: ner/evaluation_metric_properties
papers:
  - evaluating_sequence_labeling_basis_information_content
---

# Formal Properties for Sequence-Labeling Evaluation Metrics

Source: [Amigó et al. 2025](../../pdfs/evaluating_sequence_labeling_basis_information_content.pdf), see also [./evaluation.md].

## Setup

Gold standard: $\{(x_1,y_1,t_1),\dots,(x_n,y_n,t_n)\}$, where $x_i,y_i$ are start/end token positions of the $i$-th labeled span and $t_i\in T$ its label. For a label $t$: $S_t$ = gold sequences labeled $t$, $\hat S_t$ = system-predicted sequences labeled $t$. A metric $M$ compares two candidate system outputs against the same fixed gold standard; each property below is an inequality $M(\text{output}_1) > M(\text{output}_2)$ that any well-behaved metric must satisfy.

## I. Exact matching

**P1 — Correct Sequence Monotonicity.**
$$\{(x_1,y_1),\dots,(x_j,y_j)\} > \{(x_1,y_1),\dots,(x_{j-1},y_{j-1})\}$$
Adding a correct sequence to the output must raise the score.

**P2 — Wrong Sequence Monotonicity.** For spurious $(k,l)$ with $y_i<k<l<x_{i+1}$:
$$\{\dots,(x_i,y_i),(x_j,y_j)\dots\} > \{\dots,(x_i,y_i),(k,l),(x_j,y_j)\dots\}$$
Inserting a spurious sequence between two correct ones must lower the score.

## II. Boundary tolerance

Let $\epsilon$ be an integer offset, $0\le\epsilon\le y_i-x_i$.

**P3 — Overlap Monotonicity.** For $\epsilon'>\epsilon$:
$$\{\dots,(x_i+\epsilon,y_i\pm\epsilon),\dots\} > \{\dots,(x_i+\epsilon',y_i\pm\epsilon),\dots\}$$
Shrinking a positive start-offset error (under-extension into the span) must raise the score.

**P4 — Noise Monotonicity.** For $\epsilon'>\epsilon$:
$$\{\dots,(x_i-\epsilon,y_i\pm\epsilon),\dots\} > \{\dots,(x_i-\epsilon',y_i\pm\epsilon),\dots\}$$
Shrinking a negative start-offset error (over-extension beyond the span) must raise the score.

## III. Sequence structure

**P5 — Sequence Homogeneity.** For adjacent gold spans $(x_i,y_i),(x_j,y_j)$ with $x_j=y_i+1$: correctly predicting them as two separate sequences scores higher than merging into $(x_i,y_j)$.

**P6 — Sequence Completeness.** Splitting one correct gold span $(x_i,y_i)$ into two predicted pieces $(x_i,k),(k+1,y_i)$ must lower the score.

## IV. Length sensitivity

Given gold sequence $i$ longer than $j$: $y_i-x_i > y_j-x_j$.

**P7 — Sequence Length vs. Captured Words.**
$$\{\dots,(x_i+1,y_i),\dots,(x_j,y_j)\dots\} > \{\dots,(x_i,y_i),\dots,(x_j+1,y_j)\dots\}$$
Missing one correct token is more costly in the shorter of the two sequences, since one token is a larger share of a short span's identity.

**P8 — Sequence Length vs. Noisy Words.**
$$\{\dots,(x_i-1,y_i),\dots,(x_j,y_j)\dots\} > \{\dots,(x_i,y_i),\dots,(x_j-1,y_j)\dots\}$$
Symmetric statement for an extra noisy token instead of a missing correct one.

## V. Diminishing returns and informativeness

Given two equal-length gold sequences ($y_i-x_i=y_j-x_j$) and integer $n$.

**P9 — Overlap Increasing Monotonicity.**
$$\{\dots,(x_i,y_i-n),\dots,(x_j,y_j-n)\dots\} > \{\dots,(x_i,y_i-n-1),\dots,(x_j,y_j-n+1)\dots\}$$
A balanced partial capture of $n$ missing tokens on each of two equal-length sequences beats an unbalanced split with the same total miss count — the marginal value of the $(n{+}1)$-th correct token is lower than that of the first.

**P10 — Noise Increasing Monotonicity.** Mirror of P9 for noisy (over-extended) tokens rather than under-captured ones: a balanced spread of noisy tokens is penalized less than concentrating the same total noise in one sequence.

**P11 — Token Informativeness.** If $P(y_i) < P(y_j)$ (token $y_i$ rarer than $y_j$):
$$\{\dots,(x_i,y_i),\dots,(x_j,y_j-1),\dots\} > \{\dots,(x_i,y_i-1),\dots,(x_j,y_j)\dots\}$$
Missing or adding a rarer, more informative token must cost more than doing so for a more predictable one.

## VI. Our metric — property compliance

### Definition

We must have a masked conditional probability primitive: $\hat p(t\mid\text{context})$, which is currently estimated using simple corpus statistics. This is principled because we don't need any labelling here and can use any text corpus to get this estimate, the vast vast amount of training data makes saying that $\hat{p} \approx p$ defensible. Alternatively, a neural model can very easily be used in this step.

For gold span $G$ and predicted span $P$ of the same label, define the "blocks": $S=G\cap P$, $M=G\setminus P$, $X=P\setminus G$, then define the per-token credit as:
$$\text{credit}(s)=1 \quad \forall s\in S$$
$$\text{credit}(m)=\hat p\big(M \mid\text{sentence},\,S\text{ revealed}\big) \quad \forall m\in M$$
$$\text{credit}(x)=\hat p\big(X\mid\text{sentence},\,G\text{ revealed}) \quad \forall x\in X$$
Each token has its credit, but by definition it is the same across the whole the whole block. The theory here is that pseudo-log-likelihood (the obvious "other" choice) breaks when an erroneous block is made up of multiple tokens that each are very easy to find given any other. 

>**Example:** if we miss "Star Wars" in the gold span "Star Wars Movies", then $\hat{p}(\text{Star}\ |\ \text{Wars Movies})$ and $(\text{Wars}\ |\ \text{Star Movies})$ is clearly low, but the combined surprisal SHOULD be high. 

With credit available we can define the metric as a weighted token F1:
$$\mathrm{Recall}=\frac{\sum 1_{s\in S}+\sum\text{credit}(m)}{\sum|G|},\qquad \mathrm{Precision}=\frac{\sum 1_{s\in S}+\sum\text{credit}(x)}{\sum|P|},\qquad F=\text{harmonic mean}$$
Reduces exactly to token-F1 when $\text{credit}\to 0$ for all of $M,X$. 

This reasoning extends to fully unmatched spans, AKA completely missed gold spans or completely made up predicted spans. For a fully unmatched gold span, $S=\emptyset$, $M=G$, so credit$(m)=\hat p(G\mid\text{context})\ \forall m\in G$, and
$$\mathrm{Recall}=\frac{0+|G|\cdot\hat p(G\mid\text{context})}{|G|}=\hat p(G\mid\text{context}).$$
Symmetrically, a fully spurious prediction gives $\mathrm{Precision}=\hat p(P\mid\text{context})$. A totally missed span is not automatically scored $0$: a highly predictable, generic span gets a correspondingly forgiving recall even when entirely missed, consistent with the informativeness-weighting philosophy driving the whole metric rather than a special-cased exception to it.

Both are well-defined and bounded in $(0,1)$ as long as $\hat p$ never hits the boundary — which requires the underlying estimator to use additive/backoff smoothing (never returning an exact-zero probability for an unseen pattern), making that smoothing choice load-bearing for the metric being well-defined, not just a sparsity patch. 

Cross-candidate matching: greedy bipartite, 1-1, by local $F$.
### Holds by construction

**P1.** A fully matched gold span contributes credit $1$ per token to the numerator; the same span, unmatched, contributes credit $<1$ per token (generically) while the denominator is unchanged either way. Numerator strictly increases, so pooled Recall strictly increases.

**P2.** An inserted spurious span adds tokens to the denominator with credit $<1$ (generically) to the numerator — pooling a below-average-rate entry into an otherwise-correct ($=1$) output strictly lowers pooled Precision.

### Holds by the matching rule

**P5.** Under 1-1 greedy matching, a merged prediction spanning two adjacent gold entities can match only one of them; the other becomes an unmatched gold entry, generically low credit. This structural loss dominates whatever partial precision credit the merge earns from the other, genuinely-real adjacent span. Same mechanism SL-ICM needed a specific coefficient choice $(2,2,3)$ to secure — a property of the matching scheme, not a free consequence of the credit formula itself.

**P6.** Symmetric to P5: splitting a correct gold span yields one imperfect matched entry (credit $<1$ on the omitted continuation) plus one unmatched spurious entry, generically low credit.

### Holds by definition

**P11.** Credit for a missing/extra token *is* $\hat p(\cdot)$ directly, so a rarer token gives strictly less credit — this is now a one-line consequence of the definition rather than a property of a derived log-weight. Stronger than SL-ICM's own treatment: its Token Informativeness axiom is proven abstractly but the reported experiments substitute a constant $P(w)=k$ for every token (see [./evaluation.md]).

### Holds pointwise for single-token shifts; residual caveat for multi-token blocks

**P3, P4.** A single-token boundary shift moves one token from $M$ (or $X$) into $S$: its contribution to the numerator goes from $\hat p(\cdot)<1$ to exactly $1$, an unconditional gain for *any* corpus, *any* context — no information-theoretic inequality required, just $1>\hat p$. The gap that remains: shrinking a *multi-token* block by one member also changes the masking context for the block's remaining members, and whether their credit can only go up (never down) when a block-mate is revealed is the same pointwise-conditioning question as before, unresolved in general. So P3/P4 now hold unconditionally at the single-token level, with a narrower, more specific open question confined to multi-token blocks.

### Holds generically (token-count normalization)

**P7, P8.** A missed token in a span of length $l$ costs the pooled recall $\frac{1-\text{credit}(m)}{l}$-ish weight in the numerator relative to denominator $l$; holding the missed token's credit roughly comparable between a long and a short span, the smaller denominator alone makes the short-span miss cost proportionally more. Cleaner and more structural than the earlier $H(G)$-growth argument, though still not unconditional — it can be reversed if the two compared tokens' credits differ enough to offset the length effect (e.g. a very rare token missed in the long span vs. a very common one missed in the short span).

### Open — unaffected by the credit reformulation

**P9, P10.** Still equivalent to whether the cost of a block is convex in block size (a balanced split beating an unbalanced one of the same total). This is a question about how credit degrades as a *shared* masked block grows, which the switch from log-domain ratio to linear-domain per-token credit doesn't change — the same estimator, either way, may or may not have this curvature. Empirical, not settled by either version of the definition.

### Summary

| Property | Status |
|---|---|
| P1 Correct Sequence Monotonicity | Holds (construction) |
| P2 Wrong Sequence Monotonicity | Holds (construction) |
| P3 Overlap Monotonicity | Holds pointwise (single-token); open for multi-token blocks |
| P4 Noise Monotonicity | Holds pointwise (single-token); open for multi-token blocks |
| P5 Sequence Homogeneity | Holds (matching rule) |
| P6 Sequence Completeness | Holds (matching rule) |
| P7 Sequence Length vs. Captured Words | Holds generically (token-count normalization) |
| P8 Sequence Length vs. Noisy Words | Holds generically (token-count normalization) |
| P9 Overlap Increasing Monotonicity | Open — convexity question |
| P10 Noise Increasing Monotonicity | Open — convexity question |
| P11 Token Informativeness | Holds (definition), stronger than SL-ICM's own experiments |
