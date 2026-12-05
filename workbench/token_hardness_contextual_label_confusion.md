---
slug: token_hardness_contextual_label_confusion
papers: [geohard_measuring_classwise_hardness_modelling_class, complex_classification_problem_survey_measuring_classification, clusterability_theoretical_study, theory_usable_information_computational_constraints, understanding_dataset_difficulty_vusable_information, informationtheoretic_probing_minimum_description_length, dataset_cartography_mapping_diagnosing_datasets_training, formal_limitations_measurement_mutual_information, evolutionary_data_measures_understanding_difficulty_text, sensitivity_complexity_measure_sequence_classification_tasks, logme_practical_assessment_pretrained_models_transfer, evidence_intuition_transferability_estimation_encoder_selection, rankme_assessing_downstream_performance_pretrained_selfsupervised, task2vec_task_embedding_metalearning, intrinsic_dimensionality_explains_effectiveness_language_model, does_bert_make_sense_interpretable_word, putting_words_context_lstm_language_models, patterns_lexical_ambiguity_contextualised_language_models, lets_play_monopoly_bert_reveal_words, unsupervised_geometric_syntaxaware_quantification_polysemy, polysemanticity_polysemy_lexical_identity_confounds_superposition, interpreting_pretrained_contextualized_representations_reductions_static, contextual_embeddings_worth, rethinking_generalization_neural_models_named_entity, word_types_tokens_survey_approaches_word, how_contextual_contextualized_word_representations_comparing, generalisation_named_entity_recognition_quantitative_analysis, all_bark_no_bite_rogue_dimensions, sticking_mean_detecting_sticky_tokens_text]
---

## Token-Level Hardness: Contextual Confusion against Label Confusion

### The question

Fix a word type $w$ and a token-level labelling task. Two objects are attached to $w$:

- its **contextual cloud** — the set $\{h_w^{(1)}, \dots, h_w^{(n)}\}$ of contextualized embeddings the encoder assigns to its occurrences;
- its **label distribution** — the labels $\{y^{(1)}, \dots, y^{(n)}\}$ those same occurrences receive.

The proposal is that the *hardness of learning $w$* is a property of the **interaction** between the two. Each has an internal spread — call it confusion, deliberately left undefined — and the question is whether the confusion available in the vectors is adequate to the confusion demanded by the labels. Informally: the label cloud for this word has a certain entropy; can its context cloud handle it?

Two limiting cases motivate needing both sides. A word whose labels never vary is easy no matter how wildly its representation moves across contexts — the movement is task-irrelevant. A word whose labels are evenly split but whose representations barely move is maximally hard, because the discriminating signal must live in a very small displacement. A measure looking at only one side captures neither.

A natural decomposition writes each contextual vector as a type component plus a context residual, $h = \alpha_w + \varepsilon$, and asks whether the residual carries the label variation:

$$\underbrace{H(y \mid w)}_{\text{bits the labels demand}} \quad \text{against} \quad \underbrace{I(y; \varepsilon \mid w)}_{\text{bits the context residual delivers}}$$

Papers below are grouped by what they contribute: **Role A**, a general notion of hardness that could be specialised to this; **Role B**, a component — how to quantify confusion in vectors, or in labels; **Role C**, the same question approached from a different direction.

---

### What "analytical" means here, and why almost nothing qualifies

A result counts as **analytical** only if it assumes nothing about the form of $p(y \mid h)$. Anything positing a functional shape — Gaussian class-conditionals, a linear read-out, a fitted probe, a quadratic score — is **empirical**, even when its output is a closed-form expression. GeoHard is the instructive case: its score is closed-form in centroids and variances, but a first-and-second-moment statistic implicitly assumes class-conditionals for which mean and covariance are sufficient. That is an assumption about $p(y\mid h)$, so it is empirical.

Under this definition the analytically correct target is **Bayes error**,

$$R^\star = \mathbb{E}_h\Big[1 - \max_y p(y \mid h)\Big],$$

the infimum of achievable risk over all measurable classifiers. It is model-free, lower-bounds every classifier, and decomposes per label. Two facts make it unusable as stated, and together they explain the shape of everything below.

First, it is **degenerate on finite continuous data**: every embedding occurs once, so a lookup table drives the empirical conditional entropy to zero and $\hat{R}^\star = 0$ for every dataset and every encoder. Estimating it requires borrowing information across neighbouring points, and "neighbouring" *is* an inductive bias. Second, it is **invariant under bijections of $h$**: if $\phi$ is invertible then $p(y \mid \phi(h)) = p(y\mid h)$, so $R^\star(\phi(h), y) = R^\star(h,y)$. Encoders are approximately injective maps of the same text, so they all have essentially the same Bayes error and $R^\star$ cannot rank them. Any measure that *can* distinguish encoders must break bijection-invariance, and the only way to break it is to restrict the decoder. The assumptions are not sloppiness — they are what makes the question answerable at all.

#### [Formal Limitations on the Measurement of Mutual Information](../pdfs/formal_limitations_measurement_mutual_information.pdf) — **analytical**

**What it does.** Closes off the obvious alternative route. A large body of representation learning maximises variational lower bounds on $I(X;Y)$ — InfoNCE, MINE. This paper proves that from $n$ i.i.d. samples, *no* distribution-free procedure can produce a high-confidence lower bound on mutual information exceeding roughly $\log n$: if $\hat{B}$ satisfies $\Pr[\hat{B} \le I(X;Y)] \ge 1-\delta$ for all distributions, then $\hat{B} \le \log n$ with high probability. Certifying $k$ nats requires $n \sim e^k$ samples. The proof constructs, for any high-MI distribution, a near-zero-MI distribution statistically indistinguishable from it under $n$ samples — the difference carried by rare events an $n$-sample draw won't observe.

**Why it matters here.** It explains the observed saturation of variational MI bounds near $\log(\text{batch size})$, and rules out $I(h;y)$ as a way to quantify label confusion. Note the asymmetry: *upper* bounds do not suffer the obstruction. The paper's constructive suggestion — abandon distribution-free generality, work relative to a restricted function class — is precisely the route $\mathcal{V}$-information and MDL probing take.

---

### Role A — general notions of hardness we would specialise

#### [GeoHard: Towards Measuring Class-wise Hardness through Modelling Class Semantics](../pdfs/geohard_measuring_classwise_hardness_modelling_class.pdf) — **empirical**

**What it does.** The closest template for this topic. It formalises *class-wise* hardness, $H(c_k \mid \mathcal{C})$, and measures it training-free from the geometry of a frozen sentence encoder $f$. Two terms. Intra-class, capturing "diverse" semantics — how spread out a class is — as the norm of the element-wise variance vector, $H_{\text{intra}}(c_k) = \|\sigma(f(X^{c_k}))\|_2$ where $\sigma: \mathbb{R}^{N\times E} \to \mathbb{R}^E$. Inter-class, capturing "middlemost" semantics — how centrally the class sits among the others — as the negated mean $\ell_1$ centroid distance, $H_{\text{inter}}(c_k) = -\frac{1}{K-1}\sum_{i\neq k}\|\mu(f(X^{c_k})) - \mu(f(X^{c_i}))\|_1$. The score is their sum: hard = spread out and centrally located.

**Result.** Pearson $r \approx 0.885$ with class-wise F1 across eight NLI and sentiment datasets, beating instance-aggregating baselines (PVI, Thrust, Spread) by ~59%. Stable across three different sentence encoders. Because it needs no training it degrades far less than PVI at 1% training data. Applications: diagnosing class reorganisation (validating Dynasent's split of *Neutral*), and allocating in-context-learning demonstrations to the hardest class.

**Relation to the framing.** Structurally this *is* the intra/inter interaction, one level up: it operates on classes over whole-sentence embeddings, where the framing here operates on word types over token embeddings. Three gaps. It uses only the **diagonal** of the covariance, so it cannot see whether spread is aligned with the discriminative direction. It **requires labels** to form the groups, so it is not label-free. And it computes class geometry *globally*, which in sequence labelling means the separation is dominated by *which words* are entities — lexical identity does the work. Conditioning on word type removes exactly that term.

#### [How Complex Is Your Classification Problem? A Survey on Measuring Classification Complexity](../pdfs/complex_classification_problem_survey_measuring_classification.pdf) — **mixed**

**What it does.** Consolidates the Ho & Basu data-complexity programme: scalar descriptors computed from a labelled dataset that quantify intrinsic difficulty without fitting any model. It attributes difficulty to three sources — class ambiguity, boundary complexity, sample sparsity relative to dimensionality — and catalogues four families. *Feature-based*: F1 is the maximum Fisher discriminant ratio $\max_j \frac{(\mu_j^{(1)}-\mu_j^{(0)})^2}{\sigma_j^{(1)2}+\sigma_j^{(0)2}}$, with F1v the multivariate version optimising over directions, F2 the volume of per-class feature-range overlap. *Linearity*: L1–L3 fit a linear SVM and report boundary distances and error. *Neighbourhood*: N1 is the fraction of minimum-spanning-tree edges joining different classes, N2 the intra-to-inter nearest-neighbour distance ratio, N3 the leave-one-out 1-NN error. *Dimensionality*: $\text{T2} = d/n$, hypersphere coverage.

**Why it is mixed.** The F- and L-families are empirical — Gaussian-implicit or fitting a classifier. The N-family is **analytical**: by Cover & Hart, the asymptotic 1-NN error obeys $R^\star \le R_{1\text{NN}} \le 2R^\star(1-R^\star)$, so N3 is a nonparametric Bayes-error estimator assuming nothing about $p(y\mid h)$. The survey's recurring empirical finding is that **N1 and N3 predict realised classifier error best**, which is exactly what you'd expect if real data is not Gaussian.

**Relation to the framing.** The whole catalogue is defined for generic feature vectors, so it transfers unchanged to embeddings — and computing it *per word type* (treating each word's occurrences as its own mini-dataset) is the direct instantiation. The measures were designed for tabular data where $\Sigma_W$ is measurement noise; here $\Sigma_W$ is *context*, which is meaningful and manipulable. That is the gap this topic sits in.

#### [Sensitivity as a Complexity Measure for Sequence Classification Tasks](../pdfs/sensitivity_complexity_measure_sequence_classification_tasks.pdf) — **analytical** (definition) / empirical (estimation)

**What it does.** The only measure here built natively for *sequences*. Existing options are unusable: the Chomsky hierarchy is asymptotic and worst-case, Kolmogorov complexity is uncomputable, and psycholinguistic measures like surprisal describe the input without reference to the task. Sensitivity, imported from Boolean function analysis, is defined relative to a task $f$ *and* a distribution over inputs. For Boolean $f:\{0,1\}^n\to\{0,1\}$, average sensitivity is $s(f) = \mathbb{E}_x\big[\sum_i \mathbb{1}[f(x)\neq f(x^{\oplus i})]\big]$. Generalised to language, the "flip" becomes substituting a subset of tokens with LM samples conditioned on the remaining context, and sensitivity counts how many *disjoint* subsets can each independently be changed so as to flip the label.

**Result.** Estimated across GLUE/SuperGLUE with LM-sampled substitutions plus human verification. Sensitivity varies substantially across tasks and tracks their known difficulty: low-sensitivity tasks are those where bag-of-words baselines compete, high-sensitivity tasks resist shallow models and gain most from pretraining. It also predicts which *individual examples* are hard, and correlates with human processing measures. Theoretically it is linked to learnability via the Fourier spectrum of the task function.

**Relation to the framing.** Analytical by the criterion here — it posits nothing about $p(y\mid h)$, being a property of the labelling function itself. And it is the one measure whose unit is a structured, order-dependent sequence rather than a fixed-dimensional feature vector. But it measures the *task function*, not a *representation*, so it says nothing about encoder-task fit.

#### [A Theory of Usable Information Under Computational Constraints](../pdfs/theory_usable_information_computational_constraints.pdf) — **analytical** (framework)

**What it does.** Provides the principled way to break the bijection-invariance that makes Bayes error and Shannon MI encoder-blind. Fix a *predictive family* $\mathcal{V}$ of models mapping inputs (or a null input $\varnothing$) to distributions over $Y$. Define predictive entropies as the best attainable log-loss with and without access to $X$:

$$H_{\mathcal{V}}(Y) = \inf_{f\in\mathcal{V}} \mathbb{E}[-\log f[\varnothing](Y)], \qquad H_{\mathcal{V}}(Y\mid X) = \inf_{f\in\mathcal{V}} \mathbb{E}[-\log f[X](Y)],$$

and their difference $I_{\mathcal{V}}(X\to Y) = H_{\mathcal{V}}(Y) - H_{\mathcal{V}}(Y\mid X)$ — how much access to $X$ reduces attainable loss for an observer restricted to $\mathcal{V}$.

**Properties.** Non-negative, monotone in $\mathcal{V}$, recovers Shannon MI when $\mathcal{V}$ is unrestricted. It deliberately gives up two Shannon properties: it is **not symmetric** (hence the arrow — decoding $Y$ from $X$ linearly is a different question from the reverse), and it **violates the data processing inequality**, which is precisely what lets it register that an invertible scramble destroys usable information. PAC-style sample-complexity bounds are provided, with rates governed by the Rademacher complexity of $\mathcal{V}$ — a sharp contrast with the intractability of Shannon MI estimation.

**Relation to the framing.** The framework is definitional and so analytical; the assumption enters when you pick $\mathcal{V}$. Note one practical caveat for sequence labelling: the baseline term $H_{\mathcal{V}}(Y)$ is just the label entropy (best constant predictor), computable in closed form from class frequencies, so it is a normaliser rather than a discovery — all the content is in the conditional term. When comparing encoders on the same label set, it cancels entirely.

#### [Understanding Dataset Difficulty with $\mathcal{V}$-Usable Information](../pdfs/understanding_dataset_difficulty_vusable_information.pdf) — **empirical**

**What it does.** Operationalises dataset difficulty as *lack of usable information*: $\mathcal{D}$ is hard w.r.t. $\mathcal{V}$ when $I_{\mathcal{V}}(X\to Y)$ is small — explicitly relative to the model family. The technical contribution is the pointwise decomposition. Where $I_{\mathcal{V}}$ is a dataset-level expectation, **pointwise $\mathcal{V}$-information** attributes it to single instances:

$$\text{PVI}(x\to y) = -\log_2 g'[\varnothing](y) + \log_2 g[x](y),$$

with $g \in \mathcal{V}$ fine-tuned with input access and $g'$ trained on null input, so $I_{\mathcal{V}}(X\to Y) = \frac{1}{n}\sum_i \text{PVI}(x_i\to y_i)$ in expectation. High PVI = easy instance; low or negative PVI recovers mislabelled and adversarially constructed items.

**Result.** Applied at the level of input *attributes* rather than instances, it becomes an annotation-artefact detector: computing $\mathcal{V}$-information after ablating parts of the input (e.g. hypothesis-only in NLI) quantifies how much apparent signal is spurious. Measurements across SNLI, MultiNLI and ANLI align with independently known properties. Outstanding Paper, ICML 2022.

**Relation to the framing.** The per-instance analogue of what this topic wants per word type. Empirical because it requires actually training models in $\mathcal{V}$ both with and without input — so the estimate is only as good as the optimisation, and it degrades in low-resource settings (which is the axis GeoHard beats it on).

#### [Information-Theoretic Probing with Minimum Description Length](../pdfs/informationtheoretic_probing_minimum_description_length.pdf) — **empirical**

**What it does.** Replaces probe accuracy with *codelength*. Standard probing is unstable — results depend on probe capacity, seed, and training regime, and a strong enough probe fits random control labels. MDL reframes probing as transmission: how many bits to communicate labels $y_{1:n}$ to a receiver who already has $x_{1:n}$. Two estimators. The *variational* code charges for the probe's own parameters, $L = -\sum_i \log p_\theta(y_i\mid x_i) + \text{KL}(\beta\|\alpha)$. The *online* (prequential) code needs no explicit model cost — partition into blocks, train on each prefix and transmit the next block:

$$L_{\text{online}} = t_1\log_2|\mathcal{Y}| - \sum_{s=1}^{S-1}\log_2 p_{\theta_s}(y_{t_s+1:t_{s+1}} \mid x_{t_s+1:t_{s+1}}),$$

so a representation from which labels are learned *quickly, from few examples* yields a short code.

**Result.** Reported as *compression* — uniform-code length over achieved length. Far more stable than accuracy across probe architectures and hyperparameters, and it separates structure from memorisation without needing explicit control tasks: random labels barely compress, since early blocks cannot be predicted from a prefix.

**Relation to the framing.** This is the cleanest existing formalisation of "ease of learning a label from a representation" — the quantity the framing calls the capacity side. It predates PVI and is closely related to $\mathcal{V}$-information, additionally charging for the decoder's own complexity.

#### [Dataset Cartography: Mapping and Diagnosing Datasets with Training Dynamics](../pdfs/dataset_cartography_mapping_diagnosing_datasets_training.pdf) — **empirical**

**What it does.** Characterises a training set by the model's *behaviour on it during training* rather than by static properties. For instance $i$ and epoch $e$, record the gold-label probability $p_{\theta^{(e)}}(y_i^\star \mid x_i)$, and summarise the trajectory by *confidence* $\hat\mu_i = \frac1E\sum_e p_{\theta^{(e)}}(y_i^\star\mid x_i)$ and *variability* $\hat\sigma_i$, its standard deviation across epochs.

**Result.** Plotting $(\hat\sigma_i, \hat\mu_i)$ yields a data map with three regions. High-confidence/low-variability = **easy-to-learn** (the bulk of typical datasets). Low-confidence/low-variability = **hard-to-learn**, dominated by labelling errors. High-variability = **ambiguous** — and this is the finding: training *only* on the ambiguous subset matches or beats training on everything, and generalises better out of distribution, while training on the easy region alone fails to converge well. Maps are consistent across architectures and seeds, so they reflect the data rather than a run.

**Relation to the framing.** The empirical validation that the *ambiguous* region — high label confusion — is where the value is, which is exactly the regime this topic targets. Its cost is that it needs a full training run, making it a post-hoc diagnostic; that is the axis training-free geometric measures position against.

#### [Evolutionary Data Measures: Understanding the Difficulty of Text Classification Tasks](../pdfs/evolutionary_data_measures_understanding_difficulty_text.pdf) — **empirical**

**What it does.** The corpus-level text-classification instantiation of the Ho & Basu programme. Twelve statistics computable without training, of which two families dominate: *class diversity*, the label-distribution entropy $H(Y) = -\sum_c p(c)\log p(c)$ capturing imbalance, and *class interference*, measuring how much the vocabularies of different classes overlap (Jensen–Shannon divergence between per-class unigram distributions, minimum Hellinger distance). Rather than picking one, they fit a weighted combination $D(\mathcal{D}) = \sum_j w_j m_j(\mathcal{D})$ with weights found by evolutionary search maximising correlation with best-reported accuracy over 78 datasets.

**Result.** The composite correlates strongly with attainable accuracy; in ablation, class diversity and class interference carry the learned weight while surface statistics (sentence length, vocabulary size) contribute little.

**Relation to the framing.** "Class interference" is label confusion measured lexically rather than geometrically — it asks whether classes are distinguishable by word distributions, never touching a learned representation. It is the pre-embedding ancestor of what this topic measures in embedding space, and a reminder that the label side alone has a long history.

#### [Clusterability: A Theoretical Study](../pdfs/clusterability_theoretical_study.pdf) — **analytical**

**What it does.** Formalises how *conclusive* the cluster structure in a dataset is, deliberately independent of any clustering algorithm or data-generating model. Several notions are surveyed and formalised: *worst-pair-ratio* (minimum between-cluster distance over maximum within-cluster distance), *separability* notions such as $\epsilon$-separatedness (the optimal $k$-clustering cost must beat the optimal $(k{-}1)$-clustering by a factor, so that $k$ is genuinely justified), *variance-ratio* notions in the spirit of Fisher's criterion, plus a new notion based on centre-perturbation stability.

**Results.** Two, in opposite directions. Negative: these notions are **pairwise inconsistent** — for each pair one can construct data ranked highly clusterable by one and poorly by the other. So "clusterability" is a family of incomparable quantities, not one well-defined property. Positive: although standard clustering objectives are NP-hard in general, finding near-optimal clusterings of **well-clusterable data is easy** — computational hardness is concentrated exactly where the answer is least meaningful.

**Relation to the framing.** This is the honest label-free route. Averaging a label-dependent hardness score over all possible labellings is degenerate — for random partitions every class inherits the global variance and all centroids collapse to the global mean, so the expectation reduces to a constant depending only on total scatter. What survives is the *extremal* question ($\min_L$, i.e. clustering) and the *spread* over labellings, which is clusterability. The pairwise-inconsistency result is a warning that this too has no canonical form.

---

### Role B — components: quantifying each side of the interaction

#### [How Contextual Are Contextualized Word Representations?](../pdfs/how_contextual_contextualized_word_representations_comparing.pdf) — **empirical**

**What it does.** Supplies the base measurements for the vector side. *Self-similarity* of a word $w$ is the mean pairwise cosine across its occurrences,

$$\text{selfsim}(w) = \frac{1}{n(n-1)}\sum_{i\neq j}\cos\big(h_w^{(i)}, h_w^{(j)}\big),$$

measuring how much context moves the representation. *Maximum explainable variance* (MEV) is the share of a word's contextual variance captured by its first principal component — i.e. by a single static vector. *Intra-sentence similarity* measures how much tokens within one sentence collapse toward each other.

**Results.** Contextual representations are highly **anisotropic**: in upper layers, two randomly sampled words have average cosine similarity approaching 0.99, so raw cosine is dominated by shared geometry rather than content. Self-similarity drops sharply in upper layers, meaning representations become more context-specific with depth. MEV is **under 5%** in upper layers — a word's contextual variation is high-dimensional, not a single sense axis plus noise. And the counterintuitive result that matters most here: **stopwords have among the lowest self-similarity**, i.e. they are the most context-dependent tokens, despite being trivially easy to tag.

**Relation to the framing.** Self-similarity is the natural candidate for "confusion in the vectors" — and the stopword finding is the sharpest available warning against using it alone. Representational spread predicts nothing about difficulty; what matters is spread *aligned with the label-discriminative direction*. It also establishes that word types do cluster (same-word similarity exceeds cross-word similarity), which is the empirical licence for conditioning on word identity at all — though anisotropy means that claim should be checked after centering or whitening.

#### [Let's Play Mono-Poly: BERT Can Reveal Words' Polysemy Level and Partitionability into Senses](../pdfs/lets_play_monopoly_bert_reveal_words.pdf) — **empirical**

**What it does.** Refines self-similarity into the measurement most directly usable here. The problem with raw self-similarity is that it conflates spread caused by *sense variation* with spread caused by *context alone*. The design separates them: for the same polysemous word, contrast three sampling regimes — *poly-bal* (sentences balanced across up to ten senses), *poly-same* (all instantiating one sense), and *poly-rand* (natural corpus occurrences) — against monosemous words as baseline, controlling for frequency and grammatical category, both of which correlate strongly with polysemy.

**Results.** BERT separates monosemous from polysemous words in all layers, and the separation is driven by sense variation rather than context alone, since poly-same behaves like the monosemous baseline. Beyond the binary distinction, the geometry reflects the *degree* of polysemy (correlating with sense counts from lexical resources) and *partitionability* — whether occurrences form discrete clusters (homonyms) or a continuum (regular polysemy). Replicated for English, French, Spanish and Greek plus multilingual BERT, so it is not an artefact of one model.

**Relation to the framing.** The direct precedent for treating a word type's contextual cloud as an object whose geometry carries information. "Partitionability" is close to the capacity question — whether the cloud *can* support a discrete labelling — but it is assessed against senses, and as a property of the word rather than as a per-encoder diagnostic.

#### [An Unsupervised, Geometric and Syntax-aware Quantification of Polysemy](../pdfs/unsupervised_geometric_syntaxaware_quantification_polysemy.pdf) — **empirical**

**What it does.** Quantifies a word's polysemy from its contextual cloud with a different geometric primitive: not variance, but **curvature**. Build a graph over the contextual nearest neighbours of a word's occurrences, weighted using dependency structure, and compute the discrete Ollivier–Ricci curvature of each edge,

$$\kappa(u,v) = 1 - \frac{W_1(\mu_u, \mu_v)}{d(u,v)},$$

where $\mu_u,\mu_v$ are measures on the neighbourhoods of $u$ and $v$, $W_1$ is the Wasserstein-1 optimal-transport distance, and $d$ the graph distance. Curvature is negative where the graph *branches* into separate regions and positive where neighbourhoods overlap tightly, so the aggregate is low for words whose usages split into distinct clusters.

**Result.** Correlates significantly with WordNet sense counts in English, French and Spanish, roughly +0.3 correlation over prior quantification methods in English. Removing the syntactic weighting degrades it, supporting the linguistic claim that syntax and ambiguity are linked. Requires only a corpus, an encoder and a parser — no sense inventory — so it extends to low-resource languages.

**Relation to the framing.** The important contrast with variance-based measures: curvature is sensitive to whether the cloud *branches*, not merely to how far it spreads. Since the topic's question is whether a cloud can support a *partition*, branching is arguably the more apposite primitive. It is also fully label-free.

#### [RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank](../pdfs/rankme_assessing_downstream_performance_pretrained_selfsupervised.pdf) — **empirical**

**What it does.** The canonical label-free measure of representation quality. Given embeddings $Z\in\mathbb{R}^{N\times K}$ with singular values $\sigma_1\ge\dots\ge\sigma_{\min(N,K)}$, normalise the spectrum to $p_i = \sigma_i/\|\sigma\|_1 + \epsilon$ and take the **effective rank**,

$$\text{RankMe}(Z) = \exp\Big(-\sum_i p_i \log p_i\Big),$$

the exponential of the spectrum's Shannon entropy. Hyperparameter-free, scale-invariant, and interpretable as the number of directions the representation effectively occupies — softly discounting negligible singular values rather than counting them as strict matrix rank would.

**Result.** Across 5 SSL methods, 110 trained models and 11 downstream datasets, RankMe computed on *pretraining* data predicts downstream linear-probe performance on unseen targets, and selecting hyperparameters by RankMe recovers most of the accuracy of oracle selection with labelled validation data. The motivation is that the characteristic failure of joint-embedding SSL is *dimensional collapse*, which effective rank measures directly.

**Relation to the framing.** Establishes that useful label-free evaluation exists and that it converged on **spectral** properties — which makes sense: without labels, all the information in a point cloud is second-order, and the spectrum is the invariant content of that. A caveat on direction: high rank is good here because collapse is *this* training procedure's failure mode; the sign should not be assumed to transfer.

#### [All Bark and No Bite: Rogue Dimensions in Transformer Language Models](../pdfs/all_bark_no_bite_rogue_dimensions.pdf) — **empirical**

**What it does.** Shows that a very small number of outlier coordinates — "rogue dimensions" — dominate cosine similarity between contextual representations. A handful of dimensions with disproportionately large magnitude and variance drive the similarity computation, so measured similarity reflects those coordinates rather than the representation as a whole. Standardising or removing them substantially changes similarity rankings and improves correlation with human judgements.

**Relation to the framing.** A hard caveat on any geometric confusion measure computed here. Raw self-similarity, variance, or nearest-neighbour distance in contextual space is partly a report about a few coordinates. Whitening or per-dimension standardisation is not optional preprocessing but a prerequisite for the measurement meaning what it claims.

#### [Sticking to the Mean: Detecting Sticky Tokens in Text Embedding Models](../pdfs/sticking_mean_detecting_sticky_tokens_text.pdf) — **empirical**

**What it does.** Identifies *sticky tokens* — tokens that, when inserted into arbitrary sentences, pull the resulting embedding toward the global mean of the embedding space, inflating similarity with everything. It gives a detection procedure and shows these tokens degrade retrieval and similarity tasks.

**Relation to the framing.** The token-level counterpart to the rogue-dimension caveat, and directly relevant to interpreting any per-token measurement: a token near the global centroid will look minimally "confused" and maximally typical for reasons that have nothing to do with its labels. Combined with the previous paper, the two say that contextual token geometry must be corrected before any confusion measure is trusted.

#### [Interpreting Pretrained Contextualized Representations via Reductions to Static Embeddings](../pdfs/interpreting_pretrained_contextualized_representations_reductions_static.pdf) — **empirical**

**What it does.** Operationalises the type/context decomposition $h = \alpha_w + \varepsilon$. A two-stage reduction: a subword pooling $f$ collapsing wordpieces into one token vector, then a context combination $g$ aggregating a word's representations across $n$ sampled sentences into a single static vector, $w = g(h_w^{(1)},\dots,h_w^{(n)})$. Mean, max, min and last are ablated for both operators, along with $n$, the corpus, and the layer.

**Results.** **Mean pooling dominates** in both roles, and performance saturates within a few hundred contexts — so the type-level component is cheap to recover. The distilled static embeddings *outperform* word2vec, GloVe and fastText on word similarity and analogy benchmarks, meaning contextual pretraining produces better type-level lexical representations as a by-product than dedicated static methods do directly. The most lexically informative layers are not the final ones.

**Relation to the framing.** Supplies the concrete estimator for $\alpha_w$, and hence for the residual $\varepsilon = h - \alpha_w$ whose informativeness about the label is the capacity side of the question.

#### [Putting Words in Context: LSTM Language Models and Lexical Ambiguity](../pdfs/putting_words_context_lstm_language_models.pdf) — **empirical**

**What it does.** Probes the type/context split *inside* the model rather than by pooling. Two diagnostic classifiers are trained on the same hidden state $h_t$ at the position of an ambiguous target word: a **lexical** probe predicting a representation of the input word type itself ("which word is this"), and a **contextual** probe predicting a representation built from the surrounding context with the target excluded ("what does the context indicate should be here"). The design is symmetric so the two are comparable, and probing is scored by retrieval against distractors.

**Result.** Both kinds of information are present in substantial degree, but they are **not balanced**: the lexical component is recovered far more reliably than the contextual one. The imbalance correlates with errors — for words with a dominant sense the lexical prior suffices, but for balanced-sense items the contextual encoding is weaker than the task requires.

**Relation to the framing.** Directly relevant, and somewhat discouraging: it says the context residual $\varepsilon$ may carry less than the framing hopes. Caveat that it studies LSTM language models, so the specific numbers do not transfer to transformers — but the method (separately probing the two components) does.

#### [Rethinking Generalization of Neural Models: A Named Entity Recognition Case Study](../pdfs/rethinking_generalization_neural_models_named_entity.pdf) — **empirical**

**What it does.** The label side, operationalised. Aggregate NER F1 conflates recognising an entity because its surface form was memorised with inferring entity-hood from context for an unseen name. The **entity coverage ratio** (ECR) separates them: for a test mention it records the degree to which that exact mention appeared in training with the same label — 0 for unseen, 1 for seen under a single label, intermediate for a mention seen under *several* labels. That intermediate case is precisely $H(y\mid w)$: label confusion conditional on word identity. Bucketing performance by ECR (plus entity length, sentence length, label consistency) replaces a single score with an attribute-stratified breakdown.

**Results.** Two. High mention coverage is **misleading evidence** — on standard benchmarks a large fraction of test entities were seen in training, so strong F1 is attainable by memorisation alone. And more consequentially, high coverage **actively undermines generalisation**: models trained on high-coverage data lean on lexical memorisation and learn weaker context patterns, doing worse on unseen mentions than aggregate F1 suggests. The framing is *name regularity* versus *context patterns*. A third observation: context patterns need comparatively little data when a pretrained encoder is used, while name regularity does not transfer across domains.

**Relation to the framing.** ECR is the ready-made label-confusion measure at word-type granularity, and the memorisation warning is the reason the two sides must be measured jointly rather than either alone.

#### [Generalisation in Named Entity Recognition: A Quantitative Analysis](../pdfs/generalisation_named_entity_recognition_quantitative_analysis.pdf) — **empirical**

**What it does.** The corpus-side complement. Decomposes cross-genre generalisation difficulty into separately measurable factors: unseen-NE rate (proportion of test mentions never seen in training), context variability (diversity of the surrounding linguistic environment, via surrounding word and POS diversity), and feature sparsity (how densely the lexical/contextual features a model relies on are attested). Each is computed per genre and correlated against precision and recall drops.

**Result.** **Unseen entities are disproportionately responsible** for generalisation failure: genres with more novel names (social media especially) show large recall drops specifically on those mentions, while performance on *previously seen* entities is comparatively stable across genres. Context variability and feature sparsity compound the effect. So the newswire→social-media collapse is a memorisation-versus-generalisation gap concentrated on novel mentions, not uniform degradation.

**Relation to the framing.** Establishes empirically that the type-level term dominates real NER difficulty, and marks the framing's boundary: a per-sentence, per-type measure is blind to the unseen-type regime, which is exactly where this paper says most of the difficulty lives.

---

### Role C — the same question from other angles

#### [Contextual Embeddings: When Are They Worth It?](../pdfs/contextual_embeddings_worth.pdf) — **empirical**

**What it does.** The closest existing answer to this topic's hypothesis, and the main positioning risk. It compares BERT against GloVe and random embeddings across NER, sentiment, and NLU tasks along two axes. First, training-set size: the contextual advantage is largest in low-data regimes and shrinks with more labels — at industry scale GloVe and even random embeddings come within 5–10 points absolute. Second, and centrally, three corpus-level metrics are defined and used to slice the validation set: *complexity of text structure*, *ambiguity in word usage* (how many distinct labels a word type receives), and *prevalence of unseen words*.

**Result.** For the complexity and ambiguity metrics, the BERT-minus-GloVe gap is larger on the high-metric slice in **11 of 14 cases** — contextual embeddings pay off precisely where words are used ambiguously. For unseen words the pattern holds in only 2 of 7 cases, so OOV is not the driver.

**Relation to the framing.** This *is* the hypothesis — ambiguity is what contextualization resolves — already confirmed. Three differences preserve room: it works at **corpus-slice** granularity rather than per word type; it measures the realised **performance gain** of one model over another rather than the **geometric capacity** of a representation; and it therefore requires training both models rather than being a training-free encoder diagnostic. The headline finding is taken; the resolution and the framing are not.

#### [Does BERT Make Any Sense? Interpretable Word Sense Disambiguation with Contextualized Embeddings](../pdfs/does_bert_make_sense_interpretable_word.pdf) — **empirical**

**What it does.** Supplies the natural estimator. For a target word $w$, collect the contextualized embeddings of its sense-annotated training occurrences and classify a new occurrence by nearest neighbour **restricted to occurrences of the same word type**:

$$\hat{s}(h) = s_{i^\star}, \qquad i^\star = \arg\max_{i\,:\,\text{type}(h_i)=w} \cos(h, h_i).$$

Nothing is trained; the encoder is frozen and the classifier is a lookup, so every prediction is interpretable as "this occurrence resembles that one." The type restriction is what converts the problem from "where does this point sit among all tokens" to "where does it sit within its own word's cloud" — isolating within-type geometry from between-type lexical identity.

**Results.** Competitive with far more elaborate supervised WSD systems, degrading gracefully with few instances per sense. The comparative result matters more: BERT supports this scheme substantially better than **ELMo or Flair**, so BERT partitions a polysemous word's occurrences into separable sense regions where the others do not. Since the classifier is identical across encoders, the difference is attributable to geometry.

**Relation to the framing.** Two things. It is the estimator: leave-one-out 1-NN error *within* a word type is, by Cover–Hart, a nonparametric estimate of the within-type conditional Bayes error $R^\star(y\mid h, w)$ — assumption-free, unlike Fisher or GeoHard, and therefore robust to multimodal clouds. And it is proof of concept that type-conditioned geometry **discriminates between encoders**, which is the property Bayes error and the most-frequent-tag baseline both lack. What is missing is only the reframing: it is presented as a classifier, never as a measure.

#### [Patterns of Lexical Ambiguity in Contextualised Language Models](../pdfs/patterns_lexical_ambiguity_contextualised_language_models.pdf) — **empirical**

**What it does.** Approaches from linguistics rather than geometry. Starting from the established taxonomy — *homonymy* (unrelated meanings sharing a form) versus the graded subtypes of *polysemy* (metonymic alternations, metaphorical extensions) — it asks whether contextual embeddings reproduce that structure. Human similarity judgements are collected over sentence pairs instantiating different sense combinations, and compared against the model's cosine similarity $\cos(h_w^{(c_1)}, h_w^{(c_2)})$, controlling for frequency, part of speech, and sentence-level similarity.

**Result.** Uneven in an interpretable way. Homonyms are handled well — BERT-Large correlates most strongly with human ratings and reliably assigns low similarity across unrelated senses. Regular polysemy is not: for several alternation types the model's similarities fail to track the graded human ratings. So the model reproduces the **categorical** homonymy boundary far better than the **continuous** polysemy gradient, consistent with distributional contextualization capturing sense distinctions only to the extent that senses have distinct usage distributions.

**Relation to the framing.** Useful as a contrast case. It asks an **alignment** question — does the geometry *match* a human-defined structure — where this topic asks a **capacity** question — can the geometry *support* a given labelling. Different verb, and the distinction matters: a cloud whose dominant structure is register or syntax can still support a label distinction sitting on a secondary axis, which an alignment measure would score as failure.

#### [Polysemanticity or Polysemy? Lexical Identity Confounds Superposition Metrics](../pdfs/polysemanticity_polysemy_lexical_identity_confounds_superposition.pdf) — **empirical**

**What it does.** The methodological warning most specific to this topic. Mechanistic interpretability attributes a neuron firing for apparently unrelated concepts to *superposition* — compression of multiple features into shared directions. This paper argues much of that measured overlap is a **lexical confound**: the neuron fires for the shared word form "bank" before any disambiguation, not for two compressed concepts. The test is a $2\times2$ factorial crossing same/different *word form* with same/different *meaning*, yielding a *lexical-only* condition (same word, different meaning) and a *semantic-only* condition (different word, same meaning) whose activation overlaps can be compared directly.

**Results.** The lexical-only condition consistently exceeds the semantic-only condition across models from 110M to 70B parameters — shared word form, not shared concept, drives most measured overlap. The confound propagates into sparse autoencoders (18–36% of features blend senses of one word form), sits in $\le 1\%$ of activation dimensions, and filtering it improves word sense disambiguation and makes knowledge edits more selective ($p = 0.002$).

**Relation to the framing.** Independent, recent evidence for the central methodological claim here: **any geometric measurement over contextual token representations that does not stratify by word identity risks attributing to conceptual structure what is in fact lexical.** That is precisely the argument for conditioning on word type rather than measuring class geometry globally, and it also shows the lexical component is compact and removable.

#### [LogME: Practical Assessment of Pre-trained Models for Transfer Learning](../pdfs/logme_practical_assessment_pretrained_models_transfer.pdf) — **empirical**

**What it does.** The standard transferability score. Extract features $F\in\mathbb{R}^{n\times D}$ from a frozen encoder on the target data with labels $y$, posit a linear-Gaussian model with weight prior $w\sim\mathcal{N}(0,\alpha^{-1}I)$ and noise $\beta^{-1}$, and rather than fitting $w$, marginalise it out:

$$p(y\mid F,\alpha,\beta) = \int p(w\mid\alpha)\,p(y\mid F,w,\beta)\,dw,$$

optimising $\alpha,\beta$ by fixed-point evidence maximisation and reporting the normalised log maximum evidence. Because marginalising penalises solutions that fit only through large weights, it is robust where plain linear-probe accuracy is not, and it needs no learning-rate or regularisation search.

**Result.** Across classification, regression and retrieval, the LogME ranking correlates strongly with the ranking from actually fine-tuning, at a fraction of the cost. Unlike LEEP and NCE it needs no pre-trained classifier head, so it applies to self-supervised encoders.

**Relation to the framing.** Answers the adjacent question — which encoder suits a task — with a *feature-and-label statistic*. It is a single score per (encoder, task) with no per-label or per-token breakdown, and it requires labels. Its Bayesian-linear posit is exactly the kind of assumption about $p(y\mid h)$ that makes it empirical here.

#### [Evidence > Intuition: Transferability Estimation for Encoder Selection](../pdfs/evidence_intuition_transferability_estimation_encoder_selection.pdf) — **empirical**

**What it does.** Establishes transferability estimation for NLP, where encoder choice is usually made by intuition or leaderboard position. It applies LogME across a grid of pre-trained encoders and target tasks spanning text classification, **sequence labelling** (including NER and POS) and dependency parsing, with the adaptation being mainly in feature extraction — pooling must match task granularity, and the most transferable layer is not always the last.

**Result.** The LogME ranking correlates with the fine-tuned ranking in **94% of setups**, and is more reliable than the heuristics practitioners actually use (model size, popularity, same-domain pretraining), which frequently mis-rank. Correlation weakens when candidates are close in quality, when the target set is small, and for structurally complex targets like parsing where a linear read-out poorly proxies the fine-tuned model.

**Relation to the framing.** The direct prior art for "predict downstream performance from frozen representations" in NLP, including sequence labelling — so it is the baseline any encoder-diagnostic claim here would be measured against. It needs labels, and gives no per-token or per-type resolution.

#### [Task2Vec: Task Embedding for Meta-Learning](../pdfs/task2vec_task_embedding_metalearning.pdf) — **empirical**

**What it does.** Represents a *task* as a vector. Fix a probe network shared across tasks, train only a head on its frozen features for the task at hand, and take the diagonal of the Fisher information matrix of the probe's parameters as the embedding:

$$F = \mathbb{E}_{x}\,\mathbb{E}_{y\sim p_w(y\mid x)}\big[\nabla_w \log p_w(y\mid x)\,\nabla_w\log p_w(y\mid x)^\top\big],$$

with $\text{diag}(F)$ retained. Each entry records how much the task's likelihood depends on a given feature, so the embedding encodes *which features the task uses* — and two tasks using the same features are close. An asymmetric distance adds a complexity term from the embedding norm, capturing that transfer from a hard task to an easy one works better than the reverse; task complexity itself is the distance from the trivial task.

**Result.** Over a thousand classification tasks, nearest neighbours in the embedding recover semantically related categories and the induced clustering aligns with biological taxonomy without taxonomic supervision. For model selection, picking the expert nearest the target recovers near-optimal transfer.

**Relation to the framing.** The closest thing to characterising encoder–task fit *geometrically* via Fisher information, which is the same machinery as the within-class-scatter argument. But its unit is a whole task, not a label or a token, and it requires training a head per task.

#### [Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](../pdfs/intrinsic_dimensionality_explains_effectiveness_language_model.pdf) — **empirical**

**What it does.** Measures task difficulty as the dimension of the subspace needed to solve it. Re-parameterise the weights as a fixed pretrained point plus a low-dimensional displacement projected up randomly, $\theta^{(D)} = \theta_0^{(D)} + P\theta^{(d)}$, where only $\theta^{(d)}\in\mathbb{R}^d$ is trainable and $P$ is a fixed random map. The intrinsic dimension $d_{90}$ is the smallest $d$ recovering 90% of full fine-tuning performance.

**Results.** RoBERTa-large reaches $d_{90}$ of a few hundred on tasks like MRPC — $10^2$ trainable parameters standing in for $10^8$. Intrinsic dimension *decreases* with more pretraining, so pretraining is implicitly compressing the description of downstream tasks; and larger models have *lower* intrinsic dimension, inverting the naive reading of parameter count as capacity. Compression-based generalisation bounds in $d$ rather than $D$ follow, and measured $d_{90}$ correlates with generalisation gaps.

**Relation to the framing.** A difficulty measure expressed as a *dimension*, connecting to the effective-rank thread — but it requires actual fine-tuning and is defined per task, not per label or type.

#### [From Word Types to Tokens and Back: A Survey](../pdfs/word_types_tokens_survey_approaches_word.pdf) — **empirical**

**What it does.** Maps the type/token axis itself. Static embeddings assign one vector per word *type*, aggregating over occurrences and conflating senses; contextual models assign one per *token*, capturing the instance but losing the abstraction that decades of lexical-semantic evaluation presupposes. The survey traces both directions: on the static side, multi-prototype and sense embeddings, retrofitting and specialisation with external lexical knowledge, and isotropy-improving post-processing; on the contextual side, what probing has established about sense knowledge, layer-wise variation, and self-similarity; and finally the return trip — deriving static vectors by pooling contextual occurrences, and hybrid combinations.

**Relation to the framing.** The efficient coverage check for this whole area, and the source that makes explicit why the type/token distinction determines *what can be measured*: recent interest in extracting type-level vectors from contextual models is driven precisely by the need to recover interpretive machinery the token-level shift made inapplicable.

---

### Design axes

**Where the inductive bias sits.** Every usable measure commits to one; they differ only in which. *Parametric* (Gaussian-implicit): GeoHard, the F-family, RankMe — closed-form and sample-efficient, but broken by multimodal class-conditionals. *Local* ($k$-NN): N1/N3, type-restricted nearest neighbour — the weakest assumption, Bayes-consistent by Cover–Hart, but requires a ground metric and enough neighbours per cell. *Functional* ($\mathcal{V}$-restricted): $\mathcal{V}$-information, MDL probing, LogME — explicit about the decoder, but requires fitting.

**Granularity.** Corpus (Arora, Augenstein, Evolutionary Measures) → class (GeoHard, Lorena) → instance (PVI, Cartography) → word type (Ethayarajh, Mono-Poly, Wiedemann). The framing here sits at word type, the sparsest-populated cell.

**Label dependence.** Genuinely label-free: RankMe, Ethayarajh, geometric polysemy, Clusterability. Everything else needs labels — including GeoHard, whose groups *are* the labels.

**Which side is measured.** Almost every paper measures one and not the other. Ethayarajh, Mono-Poly, geometric polysemy and RankMe measure vector spread with no labels. Fu, Augenstein, Arora and Evolutionary Measures measure label ambiguity with no geometry. Only WSD-style evaluation (Wiedemann, and clustering-against-gold work) touches both at once — and does so as a *system score* aggregated over words, never as a per-word diagnostic.

**Alignment versus capacity.** The distinction worth keeping sharp. Clustering-against-gold and Haber & Poesio ask whether the *dominant* structure in a word's cloud matches the labels. This framing asks whether *any* structure supports them — a cloud may be dominated by register or syntax while the label distinction occupies a secondary axis. That is the gap between unsupervised clustering agreement and supervised separability, and it places this topic in the Fisher / type-restricted-NN family rather than the ARI-against-gold family.

**What is actually unoccupied.** Assembling the pieces: label confusion at type level exists (ECR), vector confusion at type level exists (self-similarity, MEV, curvature, partitionability), the nonparametric estimator exists (type-restricted NN), and the caveats are documented (rogue dimensions, sticky tokens, lexical confound). What no paper does is combine them into a **per-word-type, per-encoder, training-free measure of whether the contextual cloud can carry the label entropy** — and read the result as a diagnostic of encoder–task fit rather than as a system score.

---

### Quick index

| Paper | Year | Analytical? | Unit | Labels? | Training? |
|---|---|---|---|---|---|
| [Formal Limitations on MI](../pdfs/formal_limitations_measurement_mutual_information.pdf) | 2020 | **yes** | — | — | no |
| [Clusterability](../pdfs/clusterability_theoretical_study.pdf) | 2009 | **yes** | dataset | no | no |
| [Sensitivity](../pdfs/sensitivity_complexity_measure_sequence_classification_tasks.pdf) | 2021 | **yes** (def.) | sequence task | yes | no |
| [$\mathcal{V}$-information](../pdfs/theory_usable_information_computational_constraints.pdf) | 2020 | **yes** (framework) | dataset | yes | yes |
| [Lorena survey](../pdfs/complex_classification_problem_survey_measuring_classification.pdf) | 2019 | mixed | class | yes | no |
| [GeoHard](../pdfs/geohard_measuring_classwise_hardness_modelling_class.pdf) | 2024 | no | class | yes | no |
| [PVI](../pdfs/understanding_dataset_difficulty_vusable_information.pdf) | 2022 | no | instance | yes | yes |
| [MDL probing](../pdfs/informationtheoretic_probing_minimum_description_length.pdf) | 2020 | no | label set | yes | yes |
| [Cartography](../pdfs/dataset_cartography_mapping_diagnosing_datasets_training.pdf) | 2020 | no | instance | yes | yes |
| [Evolutionary Data Measures](../pdfs/evolutionary_data_measures_understanding_difficulty_text.pdf) | 2018 | no | corpus | yes | no |
| [Ethayarajh](../pdfs/how_contextual_contextualized_word_representations_comparing.pdf) | 2019 | no | word type | **no** | no |
| [Mono-Poly](../pdfs/lets_play_monopoly_bert_reveal_words.pdf) | 2021 | no | word type | senses | no |
| [Geometric polysemy](../pdfs/unsupervised_geometric_syntaxaware_quantification_polysemy.pdf) | 2022 | no | word type | **no** | no |
| [RankMe](../pdfs/rankme_assessing_downstream_performance_pretrained_selfsupervised.pdf) | 2023 | no | representation | **no** | no |
| [Rogue dimensions](../pdfs/all_bark_no_bite_rogue_dimensions.pdf) | 2021 | no | representation | no | no |
| [Sticky tokens](../pdfs/sticking_mean_detecting_sticky_tokens_text.pdf) | 2025 | no | token | no | no |
| [Reductions to static](../pdfs/interpreting_pretrained_contextualized_representations_reductions_static.pdf) | 2020 | no | word type | no | no |
| [Aina et al.](../pdfs/putting_words_context_lstm_language_models.pdf) | 2019 | no | token | yes | yes |
| [Fu et al. (ECR)](../pdfs/rethinking_generalization_neural_models_named_entity.pdf) | 2020 | no | mention | yes | yes |
| [Augenstein et al.](../pdfs/generalisation_named_entity_recognition_quantitative_analysis.pdf) | 2017 | no | corpus | yes | yes |
| [Arora et al.](../pdfs/contextual_embeddings_worth.pdf) | 2020 | no | corpus slice | yes | yes |
| [Wiedemann et al.](../pdfs/does_bert_make_sense_interpretable_word.pdf) | 2019 | no | word type | senses | no |
| [Haber & Poesio](../pdfs/patterns_lexical_ambiguity_contextualised_language_models.pdf) | 2021 | no | ambiguity type | human | no |
| [Polysemanticity or Polysemy?](../pdfs/polysemanticity_polysemy_lexical_identity_confounds_superposition.pdf) | 2026 | no | neuron/feature | yes | no |
| [LogME](../pdfs/logme_practical_assessment_pretrained_models_transfer.pdf) | 2021 | no | encoder×task | yes | no |
| [Evidence > Intuition](../pdfs/evidence_intuition_transferability_estimation_encoder_selection.pdf) | 2022 | no | encoder×task | yes | no |
| [Task2Vec](../pdfs/task2vec_task_embedding_metalearning.pdf) | 2019 | no | task | yes | yes |
| [Intrinsic Dimensionality](../pdfs/intrinsic_dimensionality_explains_effectiveness_language_model.pdf) | 2021 | no | task | yes | yes |
| [Apidianaki survey](../pdfs/word_types_tokens_survey_approaches_word.pdf) | 2023 | no | — | — | — |
