---
slug: downstream_effectiveness_labelled_methods
papers: [how_contextual_contextualized_word_representations_comparing, lets_play_monopoly_bert_reveal_words, unsupervised_geometric_syntaxaware_quantification_polysemy, interpreting_pretrained_contextualized_representations_reductions_static, logme_practical_assessment_pretrained_models_transfer, evidence_intuition_transferability_estimation_encoder_selection, leep_new_measure_evaluate_transferability_learned, transferability_hardness_supervised_classification_tasks, informationtheoretic_approach_transferability_task_transfer_learning, scalable_diverse_model_selection_accessible_transfer, task2vec_task_embedding_metalearning, taskonomy_disentangling_task_transfer_learning, exploring_predicting_transferability_nlp_tasks, intermediatetask_transfer_learning_pretrained_language_models, pretrain_efficient_intermediate_task_selection, identifying_beneficial_task_relations_multitask_learning, geohard_measuring_classwise_hardness_modelling_class, understanding_dataset_difficulty_vusable_information, theory_usable_information_computational_constraints, informationtheoretic_probing_minimum_description_length, dataset_cartography_mapping_diagnosing_datasets_training, sensitivity_complexity_measure_sequence_classification_tasks, complex_classification_problem_survey_measuring_classification, evolutionary_data_measures_understanding_difficulty_text, pitfalls_evaluation_sentence_embeddings, evaluation_sentence_embeddings_downstream_linguistic_probing, informationtheoretic_probing_linguistic_structure, designing_interpreting_probes_control_tasks, cram_single_vector_probing_sentence_embeddings, primer_bertology_know_bert_works, unified_representation_evaluation_framework_downstream_tasks, task_priors_enhancing_model_evaluation_considering, forecasting_downstream_performance_llms_proxy_metrics, size_does_fit_evaluating_model_selection, mteb_massive_text_embedding_benchmark, senteval_evaluation_toolkit_universal_sentence_representations, intrinsic_dimensionality_explains_effectiveness_language_model, does_selfsupervised_pretraining_perform_streaming_data]
---

## Downstream Effectiveness: everything outside our exact setting, and what we can take from it

### Why this file exists

Our target setting has **two** conditions: label-free (encoder plus unlabelled dataset, nothing else) *and* downstream-claiming (the measure is validated as predicting task outcomes). The [companion file](./label_free_encoder_diagnostics.md) holds the work satisfying both. This file holds everything that fails one of them, and the two failure modes are kept separate:

- **Sections 1–5 fail *label-free*.** They need task labels, a source classification head, a training run, or a fixed benchmark suite.
- **Section 6 fails *downstream-claiming*.** These are label-free geometric measures on text, developed in NLP interpretability, that characterise what a representation contains but were **never validated as predicting downstream performance**. They are validated against lexical ground truth instead — WordNet sense counts, sense-balanced sampling, word-similarity benchmarks.

That second group is the more interesting exclusion, because those papers study exactly the objects we care about (word types, contextual clouds, token geometry) and stop one step short of the claim we need. See §6.

Everything here still matters, in four distinct ways, and each entry below is annotated with which:

- **[BASELINE]** — a competitor we will be measured against, or a method whose numbers set expectations.
- **[TARGET]** — a quantity our diagnostic could be validated by *correlating against*.
- **[WARNING]** — a documented reason why claims of this kind get doubted.
- **[BORROW]** — machinery reusable in our setting with modification.

---

## 1. Transferability estimation — the direct competitors

The shared shape: score a pretrained model against a target task from frozen features, no fine-tuning. Every one requires **target labels**. That is the single difference from our setting, and it is decisive — these can rank encoders *only after* you have annotated data.

#### [LogME](../pdfs/logme_practical_assessment_pretrained_models_transfer.pdf) — **[BASELINE]**

Fits a Bayesian linear model on frozen features $F$ with labels $y$ and marginalises the weights out, scoring by log maximum evidence $p(y \mid F, \alpha, \beta)$ with hyperparameters set by fixed-point evidence maximisation. Because marginalisation penalises solutions that fit only through large weights, it is robust where plain probe accuracy is not, and needs no learning-rate search.

*Why it's the baseline.* It is the standard, it works for self-supervised encoders (features only, no head), and it is seconds rather than hours. Any encoder-ranking claim gets compared to it.

#### [Evidence > Intuition](../pdfs/evidence_intuition_transferability_estimation_encoder_selection.pdf) — **[BASELINE]**

Establishes LogME for NLP across text classification, **sequence labelling** (NER, POS) and parsing, reporting rank correlation with fine-tuned performance in **94% of setups** and beating the heuristics practitioners actually use — model size, popularity, same-domain pretraining. Also reports where it weakens: close candidates, small targets, structurally complex tasks where a linear read-out is a poor proxy.

*Why it matters most.* This is the closest published work to "predict which encoder suits my NLP task," it covers sequence labelling specifically, and it is the number a reviewer will hold us to.

#### [LEEP](../pdfs/leep_new_measure_evaluate_transferability_learned.pdf) — **[BASELINE]**

Builds an empirical joint from the source model's soft predictions and target labels, $\hat P(y,z) = \frac1n\sum_{i:y_i=y}\theta(x_i)_z$, and scores by the log-likelihood of the target labels under the resulting empirical predictor. One forward pass, works few-shot.

*Structural limitation worth knowing.* It requires a **source classification head**, so it excludes self-supervised encoders entirely — which is exactly the gap LogME filled.

#### [NCE / Transferability and Hardness](../pdfs/transferability_hardness_supervised_classification_tasks.pdf) — **[BORROW]**

Defines transferability as negative conditional entropy between label sequences, $-H(y_b \mid y_a)$, and task hardness as conditional entropy relative to a reference task. Computed from label sequences alone — no features at all.

*What to borrow.* The **hardness-as-conditional-entropy** framing is clean and general, and its blindness to the representation is instructive: two encoders with identical predictions score identically, which is precisely the degeneracy that motivates representation-sensitive measures.

#### [H-score](../pdfs/informationtheoretic_approach_transferability_task_transfer_learning.pdf) — **[BORROW]**

From HGR maximal correlation:

$$\mathcal{H}(f) = \operatorname{tr}\Big(\operatorname{cov}(f(X))^{-1}\operatorname{cov}\big(\mathbb{E}_{X\mid Y}[f(X)\mid Y]\big)\Big)$$

— reward separated class-conditional means, penalise redundant or high-variance features. A multivariate signal-to-noise ratio over the feature space.

*What to borrow.* This is the **between-over-within Fisher structure** in its cleanest form, and it is exactly what LiDAR later transplanted into a label-free setting by manufacturing surrogate classes. If we want a discriminant-style criterion without labels, this is the template and LiDAR is the precedent. Its instability — the matrix inverse fails when feature dimension approaches sample count — is a warning about naive porting.

#### [PARC](../pdfs/scalable_diverse_model_selection_accessible_transfer.pdf) — **[BORROW]** and **[WARNING]**

Correlates the pairwise feature-distance matrix with the pairwise label-distance matrix by Spearman rank:

$$\text{PARC} = \text{Spearman}\big(\text{vec}(D_{\text{feat}}),\ \text{vec}(D_{\text{label}})\big).$$

*Warning:* the paper's first contribution is showing prior scores were benchmarked on unrealistically **homogeneous model zoos** and degrade badly on diverse ones. Our evaluation design should not repeat that.

*Borrow:* the rank-correlation-of-similarity-structures construction is representational similarity analysis, is invariant to monotone rescaling — attractive given the anisotropy problems — and needs no head. The *labels* side is what we'd have to replace.

#### [One size does not fit all](../pdfs/size_does_fit_evaluating_model_selection.pdf) — **[WARNING]**

14 transferability scores, 11 datasets, CNN and ViT, matched conditions. **No score is best everywhere**; effectiveness depends systematically on dataset granularity and backbone family. Also reports computational cost, identifying which scores are usable under constraints.

*Use it for.* The claim that primary-literature comparisons are not directly comparable, and that score choice should be conditioned on target properties. It is entirely image classification, so whether the pattern holds for sequence labelling is untested — which is a gap, not a defence.

---

## 2. Task transfer and task similarity

Shifts the question from *which encoder* to *which source task*. All require labelled source and target tasks.

#### [Taskonomy](../pdfs/taskonomy_disentangling_task_transfer_learning.pdf) — **[TARGET]**

26 vision tasks on shared images, every pairwise transfer actually trained, normalised by ordinal comparison into an affinity matrix, then a Boolean Integer Program selects what to supervise under a budget — yielding roughly **one-third to one-half** annotation savings.

*Why [TARGET].* It defined the ground truth that the whole cheap-score literature validates against: a score is credible if it reproduces a Taskonomy-style ordering without paying for it. The analogous "ground truth by exhaustion" is what our diagnostic would need.

#### [Task2Vec](../pdfs/task2vec_task_embedding_metalearning.pdf) — **[BORROW]**

Embeds a *task* as the diagonal Fisher information of a shared probe network fine-tuned on it, so the vector records which features the task relies on. Asymmetric distance adds a complexity term, and task complexity is the distance from the trivial task.

*Borrow.* "Which features does this task use" is exactly the dual of "which inputs does this encoder rely on." Fisher diagonal is the standard instrument for the former; whether an analogous construction exists on the input side is a real question.

#### [Exploring and Predicting Transferability across NLP Tasks](../pdfs/exploring_predicting_transferability_nlp_tasks.pdf) — **[TARGET]**

3000+ transfer experiments over 33 NLP tasks. Three findings: gains concentrate in **low-resource targets**; transfer helps between superficially unrelated tasks; **negative transfer is common**. Task embeddings (Fisher-based) plus dataset text embeddings predict which sources will help, converting $O(n^2)$ search into $O(n)$ retrieval.

*Use it for.* The NLP-native ground truth, and the low-resource framing — the regime where any cheap diagnostic has practical value at all.

#### [Intermediate-Task Transfer: When and Why?](../pdfs/intermediatetask_transfer_learning_pretrained_language_models.pdf) — **[WARNING]**

110 intermediate–target pairs with RoBERTa plus 25 probing tasks. Gains come from intermediate tasks requiring **high-level reasoning**; surface-oriented ones help little or hurt.

*The warning, and it is aimed straight at us.* Probing profiles of intermediate-trained encoders **do not predict** transfer gain — correlations are weak and inconsistent, and no probe emerges as a reliable predictor. Knowing what linguistic information an encoder contains is a poor guide to whether it will help downstream.

#### [What to Pre-Train on?](../pdfs/pretrain_efficient_intermediate_task_selection.pdf) — **[BASELINE]**

Shows cheap **embedding-based similarity** selects beneficial intermediate tasks about as well as expensive alternatives, in the adapter setting where a library of intermediate adapters is built once and retrieved thereafter.

*Use it for.* Evidence that simple similarity is hard to beat — the bar a more elaborate diagnostic must clear.

#### [Identifying Beneficial Task Relations](../pdfs/identifying_beneficial_task_relations_multitask_learning.pdf) — **[BORROW]**

90 pairwise multi-task combinations. Static **dataset features** (size, label entropy, OOV rate) predict poorly; **learning-curve features** predict well — multi-task helps when the main task's curve plateaus early while the auxiliary's is still steep.

*Borrow, and note the pattern.* Training dynamics beat static data statistics — the same conclusion Dataset Cartography reached at instance level. Any static diagnostic has to answer why it should do better than the statistics that failed here.

---

## 3. Dataset and task difficulty

Different question: not which encoder, but how hard the task is. All need labels.

#### [GeoHard](../pdfs/geohard_measuring_classwise_hardness_modelling_class.pdf) — **[BASELINE]** and **[BORROW]**

Class-wise hardness from frozen sentence-encoder geometry: intra-class spread $\|\sigma(f(X^{c_k}))\|_2$ plus negated inter-class centroid distance. Training-free, $r\approx 0.885$ with class-wise F1, robust across encoders, beats instance-aggregating baselines by ~59%.

*The closest structural template we have* — geometry of a frozen encoder predicting per-class downstream performance. Three gaps to exploit: it uses only the **diagonal** covariance, it is **sentence-level**, and it **requires labels** to form the groups.

#### [$\mathcal{V}$-usable information](../pdfs/theory_usable_information_computational_constraints.pdf) — **[BORROW]**

$I_{\mathcal V}(X\to Y) = H_{\mathcal V}(Y) - H_{\mathcal V}(Y\mid X)$, restricting the predictive family. Non-symmetric, violates the data processing inequality — which is what lets it register that an invertible scramble destroys *usable* information.

*Borrow the vocabulary at minimum.* It is the correct way to say "present but not accessible," and any claim that a representation "lacks" information should be stated as $\mathcal V$-relative rather than absolute.

#### [PVI / Dataset Difficulty](../pdfs/understanding_dataset_difficulty_vusable_information.pdf) — **[TARGET]**

Pointwise $\mathcal V$-information scores individual instances; low PVI recovers mislabelled and adversarial items. Applied to input *attributes*, it detects annotation artefacts.

*Use as [TARGET].* A per-instance difficulty ground truth to correlate a cheap diagnostic against. Note it degrades in low-resource settings — the axis GeoHard beats it on, and the same axis any training-free measure competes on.

#### [MDL probing](../pdfs/informationtheoretic_probing_minimum_description_length.pdf) — **[BORROW]**

Replaces probe accuracy with **codelength**; the online code

$$L_{\text{online}} = t_1\log_2|\mathcal Y| - \sum_{s}\log_2 p_{\theta_s}(y_{t_s+1:t_{s+1}} \mid x_{t_s+1:t_{s+1}})$$

charges for how quickly labels become predictable from a prefix, so memorising probes pay for themselves. Far more stable than accuracy across probe architectures.

*Borrow.* The cleanest formalisation of "ease of extraction," and the natural way to report any probe-based validation without inheriting the instability the probing literature is criticised for.

#### [Dataset Cartography](../pdfs/dataset_cartography_mapping_diagnosing_datasets_training.pdf) — **[TARGET]**

Confidence and variability of gold-label probability across epochs, yielding easy / hard / **ambiguous** regions. Training on the ambiguous subset alone matches or beats full training and generalises better OOD.

*Use as [TARGET].* A per-instance difficulty map with established validity — and the finding that value concentrates in the ambiguous region is what makes difficulty diagnosis worth doing at all.

#### [Sensitivity](../pdfs/sensitivity_complexity_measure_sequence_classification_tasks.pdf) — **[BORROW]**

Complexity of a sequence task as the number of disjoint input subsets that can each independently be changed to flip the label — Boolean-function sensitivity generalised to language, estimated by LM-sampled substitutions.

*Borrow.* The only complexity measure here built natively for **sequences** rather than fixed-dimensional vectors, and its perturbation-based estimation is structurally the same move as the selector's deletion intervention.

#### [Lorena survey](../pdfs/complex_classification_problem_survey_measuring_classification.pdf) and [Evolutionary Data Measures](../pdfs/evolutionary_data_measures_understanding_difficulty_text.pdf) — **[BORROW]**

The Ho & Basu catalogue: Fisher ratio (F1), overlap (F2), linear separability (L1–L3), neighbourhood measures (N1–N3), sparsity (T1–T2) — with the recurring finding that **N1 and N3 predict realised error best**, consistent with real data not being Gaussian. The Evolutionary paper is the corpus-level text instantiation, where class diversity and class interference dominate a fitted composite.

*Borrow.* Twenty-plus validated descriptors, defined for generic feature vectors, computable on embeddings, and applicable per-class or per-word-type. Note that N3 (leave-one-out 1-NN error) is a **Bayes-error estimator** by Cover–Hart, which makes it the least assumption-laden of the family.

---

## 4. The methodological warnings — read these before claiming anything

This is the block that determines how a representation-level diagnostic gets received.

#### [Pitfalls in the Evaluation of Sentence Embeddings](../pdfs/pitfalls_evaluation_sentence_embeddings.pdf) — **[WARNING]**

Average Spearman correlation between probing results and transfer results is **0.64** — moderate, not predictive. Worse, correlations are **unstable across encoder sets**: Conneau et al. found word content most predictive of downstream performance, Perone et al. found it least. Which probes look informative is an artefact of which models are in the comparison.

**The single most important citation in this file for us.** Any claim that a representation-level measurement predicts downstream utility will be met with this paper.

#### [Perone et al.](../pdfs/evaluation_sentence_embeddings_downstream_linguistic_probing.pdf) — **[WARNING]**

The other half of that documented contradiction — same probing suite, opposite conclusion about which probe matters, attributable purely to the encoder set compared.

#### [Information-Theoretic Probing for Linguistic Structure](../pdfs/informationtheoretic_probing_linguistic_structure.pdf) — **[WARNING]** and **[BORROW]**

By the data processing inequality $I(\text{sentence};T) \ge I(R;T)$, so a contextual representation **cannot contain more information** than the raw text. Therefore probing accuracy measures **ease of extraction, not presence**. This directly opposes control-task methodology: since the goal is estimating MI, use the *most powerful* probe available, because a weaker one gives a looser lower bound.

*Both roles.* It is the clean statement of the presence/accessibility distinction, and it is why "the representation lacks X" is almost always the wrong claim.

#### [Control tasks](../pdfs/designing_interpreting_probes_control_tasks.pdf) — **[WARNING]**

The opposing position: restrict probe capacity and report selectivity, so that high accuracy indicates encoded structure rather than probe memorisation. The Pimentel/Hewitt-Liang disagreement is unresolved, and any probing-based validation has to pick a side explicitly.

#### [What you can cram into a single vector](../pdfs/cram_single_vector_probing_sentence_embeddings.pdf) — **[TARGET]**

The probing suite everything above argues about. Still the standard instrument for characterising what a sentence representation encodes.

#### [A Primer in BERTology](../pdfs/primer_bertology_know_bert_works.pdf) — **[WARNING]**

150+ studies consolidated: layer-wise organisation, attention-head redundancy, the unreliability of attention as explanation, and a catalogue of why probing results contradict each other across papers. The map of what has already been claimed, and of the controls needed to claim it.

---

## 5. Evaluation-protocol design

#### [MTEB](../pdfs/mteb_massive_text_embedding_benchmark.pdf) — **[BASELINE]** and **motivation**

8 task types, 58 datasets, 112 languages, 33 models. Headline finding: **no single method dominates across tasks**.

*This is the cleanest one-line motivation available for a per-task encoder analyzer.* If no encoder is universally best, then choosing per task is the operative problem — and something has to do the choosing.

#### [SentEval](../pdfs/senteval_evaluation_toolkit_universal_sentence_representations.pdf) — **[BASELINE]**

The predecessor toolkit and the source of the transfer-task suite that the probing-correlation arguments are conducted over.

#### [Towards a Unified Representation Evaluation Framework](../pdfs/unified_representation_evaluation_framework_downstream_tasks.pdf) — **[BORROW]**

Argues downstream probing measures only *availability of task-relevant information*, and adds equivariance, invariance, disentanglement over controllable factors of variation. Finds models with **equal downstream accuracy behave substantially differently** on these — so equal accuracy hides functionally different mechanisms.

*Borrow the argument.* It is a recent, explicit case that default evaluation is under-specified. Caveat: its measurements need independently manipulable factors, which vision and speech have via augmentations and text largely does not.

#### [Task Priors](../pdfs/task_priors_enhancing_model_evaluation_considering.pdf) — **[BORROW]**

Defines a probability distribution over downstream tasks so that **expected** performance and its **variance** across the whole task space become computable, replacing a hand-picked suite.

*Borrow.* It makes explicit the implicit assumption inside every label-free score — that some task prior is being assumed. The variance quantity is the more useful half: it distinguishes uniformly-adequate from excellent-here-useless-there, which no fixed suite can. Caveat: an unstructured uniform prior degenerates, so the framework is only as informative as the prior is meaningfully non-uniform.

#### [Forecasting Downstream Performance of LLMs](../pdfs/forecasting_downstream_performance_llms_proxy_metrics.pdf) — **[BASELINE]**

Same problem in the training-decision setting: cross-entropy is smooth but loosely coupled to capability, small-scale benchmark accuracy is noisy and often at chance. Studies proxies that forecast the *ordering* of configurations. Reports the same failure mode as the transferability literature — proxies degrade when candidates are close.

#### [Intrinsic Dimensionality Explains Fine-Tuning](../pdfs/intrinsic_dimensionality_explains_effectiveness_language_model.pdf) — **[BORROW]**

Task difficulty as the dimension of the random subspace needed to fine-tune: $\theta^{(D)} = \theta_0^{(D)} + P\theta^{(d)}$, with $d_{90}$ a few hundred for RoBERTa-large on several tasks. Intrinsic dimension **decreases with more pretraining** and with larger models.

*Borrow.* Difficulty expressed as a dimension, connecting to the effective-rank family — but it requires actual fine-tuning, so it is a validation target rather than a diagnostic.

#### [Streaming SSL pretraining](../pdfs/does_selfsupervised_pretraining_perform_streaming_data.pdf)

Peripheral — concerns how to pretrain under sequential data arrival, not how to evaluate the result. Catalogued for completeness.

---

## 6. Label-free text geometry that never makes the downstream claim

These four are **fully label-free** and **native to text** — they satisfy the first of our two conditions perfectly, and they operate at word-type granularity, which the vision-SSL measures cannot. They are excluded from the companion file for one reason: **none of them validates its measure against downstream task performance.** Each is validated against a lexical ground truth instead.

That is the exclusion worth dwelling on. The vision lineage has the validation methodology and the wrong objects; this group has the right objects and no validation methodology. Joining the two is the opening.

#### [Ethayarajh: self-similarity, isotropy, MEV](../pdfs/how_contextual_contextualized_word_representations_comparing.pdf) — EMNLP 2019 — **[WARNING]** and **[BORROW]**

**The measures.** For word type $w$ with representations across contexts $c$, at layer $\ell$, self-similarity is $\text{SS}^\ell(w) = \mathbb{E}_{c \ne c'}[\cos(v_w^{(c,\ell)}, v_w^{(c',\ell)})]$ — 1 means context is ignored, near 0 means every occurrence is context-specific. **Isotropy** is the same quantity over *random* pairs rather than occurrences of one word, which should approach 0 for a genuinely isotropic distribution since random high-dimensional directions are near-orthogonal. **MEV** is the share of a word type's contextual variance captured by a single static direction.

**Why it is here and not in the companion file.** The paper is descriptive geometry. It explains *why* raw BERT vectors do poorly on similarity benchmarks — the cone structure — but it never proposes self-similarity or MEV as predictors of encoder quality, and never validates them against downstream outcomes. The downstream connection is diagnostic of one known failure, not a general claim.

**[WARNING] — three findings that constrain the companion file as tightly as rogue dimensions do.**

*Anisotropy is severe and rises with depth.* In upper layers two randomly chosen words average cosine near 0.99, on BERT, ELMo and GPT-2 alike. Any raw-cosine measurement in that regime is dominated by shared geometry rather than by the words.

*MEV is under 5% in upper layers.* A word's contextual variation is genuinely high-dimensional, not one sense axis plus noise. This kills the simplest model of a contextual cloud — type vector plus a few sense offsets — and means any measure summarising a cloud by one or two directions discards nearly all of it.

*Stopwords have among the lowest self-similarity.* "The" moves enormously across contexts and is trivially easy in every task. **Representational spread on its own predicts nothing about difficulty or usefulness.** This is the single most important negative result for any proposal reading spread as hardness, and the empirical form of the argument that a one-sided measure cannot work.

**[BORROW].** Self-similarity is the granularity primitive the whole word-type lineage is built on, and it is one line of code.

#### [Mono-Poly](../pdfs/lets_play_monopoly_bert_reveal_words.pdf) — Garí Soler & Apidianaki (TACL 2021) — **[BORROW]**

**The question.** Not "which sense does this occurrence have" but "does the model encode *how ambiguous* this word type is, and whether its usages separate cleanly."

**The experimental design is the contribution.** Self-similarity confounds sense variation with plain contextual variation, so three sampling regimes are contrasted **for the same polysemous word**: *poly-bal* (sentences balanced across up to ten senses), *poly-same* (all one sense), *poly-rand* (natural occurrences), with monosemous words as baseline. If the model encodes polysemy, poly-bal should show markedly lower self-similarity than poly-same, and monosemous words should look like poly-same. Frequency and part of speech are controlled, since both correlate with polysemy and would otherwise carry the effect.

**The result.** Exactly that pattern, across all layers: the separation is driven by *sense* variation, not contextual variation, since poly-same behaves like the monosemous baseline. Beyond the binary distinction the geometry reflects the **degree** of polysemy (correlating with lexical-resource sense counts) and **partitionability** — whether occurrences cluster into discrete groups, as for homonyms, or form a continuum, as for regular polysemy — assessed by clustering the occurrence set and measuring cluster quality. Replicated in English, French, Spanish, Greek and multilingual BERT.

**Why it is here.** Partitionability is the closest thing in the literature to a label-free statement about whether a representation can support a **discrete labelling** — our question, asked geometrically, at the right granularity. But the partition is *senses*, fixed in advance by a lexicon, and validated against that lexicon. It never asks whether partitionability predicts how well a model learns a task over that word.

**[BORROW] — the design lesson.** The poly-bal / poly-same contrast is a **control for the confound**, not a correction of the metric. That is cleaner methodology than trying to build a spread measure immune to context, and the analogue for us is direct: contrast the same word type across matched and mismatched conditions rather than normalising its spread away.

#### [Geometric quantification of polysemy](../pdfs/unsupervised_geometric_syntaxaware_quantification_polysemy.pdf) — Goel, Sharma, Kumaraguru (EMNLP 2022) — **[BORROW]**

**A different geometric primitive.** For a target word, embed its occurrences, build a graph over contextual nearest neighbours with edges weighted by dependency-structure information, and compute discrete **Ollivier–Ricci curvature**:

$$\kappa(u,v) = 1 - \frac{W_1(\mu_u, \mu_v)}{d(u,v)},$$

with $\mu_u, \mu_v$ measures on the neighbourhoods, $W_1$ Wasserstein-1, $d$ graph distance. Curvature is **negative where the graph branches** and positive where neighbourhoods overlap tightly. Aggregating gives a score low for words whose usages split into distinct clusters, high for words with one coherent usage region.

**Evidence.** Curated datasets controlling sense number and balance, in English, French and Spanish. Correlates with WordNet, roughly **+0.3 correlation** over prior quantifications in English. Needs only a corpus, encoder and dependency parser, so it extends to languages with no sense inventory. Removing the syntactic weighting degrades the correlation.

**[BORROW] — the primitive is the point.** Curvature is sensitive to whether a cloud **branches**, not to how far it spreads. Structurally different from any variance, spectral, or self-similarity measure, and arguably the *correct* question if the target is whether a discrete partition is supportable: a cloud can be enormous and unbranched (useless for partitioning) or tight and bimodal (highly partitionable). Given Ethayarajh's stopword result, a measure distinguishing those two cases is precisely what spread-based scores lack. Cost caveat: optimal transport on per-word-type neighbour graphs is the most expensive thing in either file, and the parser is an external dependency that weakens the "encoder and dataset only" claim.

#### [Reductions to static embeddings](../pdfs/interpreting_pretrained_contextualized_representations_reductions_static.pdf) — Bommasani, Davis, Cardie (ACL 2020) — **[BORROW]**

**What it provides.** The clean operationalisation of the decomposition $h = \alpha_w + \varepsilon$ into type component and context residual. A *subword pooling* $f$ collapses wordpieces into a token vector, a *context combination* $g$ aggregates across $n$ sampled sentences,

$$w = g\big(h_w^{(1)}, \dots, h_w^{(n)}\big), \qquad h_w^{(i)} = f\big(\text{subword vectors of } w \text{ in context } i\big),$$

with mean, max, min and last ablated for both operators, plus $n$, source corpus and layer as further factors.

**The findings that make it usable.** **Mean pooling dominates in both roles**, and performance **saturates within a few hundred contexts** — so $\alpha_w$ is cheap and there is no need to agonise over the aggregation. The distilled static vectors *outperform* word2vec, GloVe and fastText on word similarity, relatedness and analogy, across BERT, GPT-2, RoBERTa, XLNet and DistilBERT. The most lexically informative layers are **not the final ones**.

**Why it is here.** Its evaluation is lexical benchmarks, and it proposes a *reduction*, not a quality diagnostic. It makes no claim that anything about $\alpha_w$ or $\varepsilon$ predicts downstream performance.

**[BORROW] — it is infrastructure for everything else.** Every per-word-type measure presupposes a defensible split of lexical component from contextual residual, and this establishes that mean pooling suffices and how many contexts are needed. It is what makes the residual $\varepsilon$ — the object that actually carries context-dependent task signal — well defined.

---

### How this file feeds the work

**What we must beat or cite:** LogME and Evidence > Intuition are the direct competitors, with the latter covering sequence labelling specifically. Any encoder-ranking claim is measured against them, and our differentiator is that they need target labels and we do not.

**What we validate against:** Taskonomy-style exhaustive transfer, Vu et al.'s NLP transfer map, per-class F1 as GeoHard uses it, PVI and Cartography at instance level. Whatever cheap thing we compute has to correlate with one of these.

**What we borrow:** the Fisher between-over-within structure (H-score, and LiDAR's label-free adaptation of it), rank-correlation of similarity structures (PARC), codelength rather than accuracy (MDL), perturbation-based complexity (Sensitivity), the Ho & Basu descriptor catalogue applied per word type, and from §6 the whole word-type geometric toolkit — self-similarity as the primitive, the poly-bal/poly-same confound control as the design pattern, curvature-as-branching as the alternative to spread, and mean pooling as the validated type/context split.

**The specific opening §6 creates.** Those four papers measure the right objects and stop short of the downstream claim; the companion file's six make the downstream claim on the wrong objects. Nobody has taken a word-type geometric measure and validated it as a predictor of downstream task performance. That join — a LiDAR-style Fisher criterion with word types as surrogate classes, or a curvature/partitionability score, validated against per-word or per-class F1 the way GeoHard validates against class-wise F1 — is the concrete experiment sitting in the seam between the two files.

**What constrains the claim we can make.** Probing correlates with transfer at only 0.64 and inconsistently (Pitfalls); probing profiles fail to predict intermediate-task gain (Pruksachatkun); probing measures accessibility not presence (Pimentel); static dataset statistics lost to learning-curve features (Bingel & Søgaard); and no transferability score wins everywhere (One size). Together these say a representation-level diagnostic must be validated **directly against downstream outcomes**, not argued for from what it reveals about the representation — and that the validation must span enough encoders and tasks that it does not become another artefact of the comparison set.
