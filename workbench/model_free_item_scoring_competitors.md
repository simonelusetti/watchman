---
slug: model_free_item_scoring_competitors
papers: [inconsistency_detection_semantic_annotation, detecting_errors_partofspeech_annotation, detecting_inconsistencies_treebanks, errator_tool_help_detect_annotation_errors, inconsistencies_crowdsourced_slotfilling_annotations_typology_identification, outlier_detection_improved_data_quality_diversity, cute_stroke_analysis_rule_neural_networkbased, annotation_error_detection_analyzing_past_present, instance_level_analysis_data_complexity, complex_classification_problem_survey_measuring_classification, geohard_measuring_classwise_hardness_modelling_class, characterizing_instance_hardness_classification_regression_problems, confident_learning_estimating_uncertainty_dataset_labels, dataset_cartography_mapping_diagnosing_datasets_training, understanding_dataset_difficulty_vusable_information, bad_pos_taggers_crosscorpora_settings_evaluating]
---

## Model-Free Item Scoring: the direct competitor set

### What defines the set

A method belongs here if it assigns a score to an individual labelled item using only **labels, surface forms, and optionally a frozen encoder** — no task-specific head trained on the data being scored. That input budget, not the stated goal, is what makes two methods comparable. Section 5 holds the methods that break the budget; they are the performance ceiling, not competitors.

Every method in Sections 1–3 has the same shape: **pick a grouping, measure dispersion inside it.** The grouping and the dispersed quantity are the two design axes, and the table at the end sorts the field by them.

---

### 1. Grouping by surface form or n-gram, measuring label dispersion

[Hollenstein, Schneider & Webber 2016](../pdfs/inconsistency_detection_semantic_annotation.pdf) rank *types* — not tokens — by two statistics over the labels a type receives. Entropy $H_S = -\sum_\ell p_S(\ell)\log_2 p_S(\ell)$, and a weighted discrepancy

$$\mathrm{wdiscrep}(S) = \frac{\max_\ell n^\ell_S - \min_\ell n^\ell_S}{\left|\{\, \ell \mid n^\ell_S > 0 \,\}\right|}\cdot n_S$$

Two details govern how the paper relates to any hardness measure. Types are ranked in **ascending** entropy — low entropy means high suspicion, because a lone minority label on a peaked type is the likely mistake. And the paper's reported false positives are *end*, *place*, *stuff*: genuinely polysemous items whose label legitimately varies. The paper explicitly seeks "to distinguish inconsistencies from linguistic ambiguities", and closes by naming the step it does not take — conditioning the entropy on context.

[Dickinson & Meurers 2003 (EACL)](../pdfs/detecting_errors_partofspeech_annotation.pdf) is the ancestor of the whole family. A **variation n-gram** is a recurring word sequence in which one position, the *variation nucleus*, is annotated differently across occurrences. Variation is either ambiguity or error, and the paper's claim is that **context length arbitrates**: the longer the identical surrounding material, the more likely it is an error. Two heuristics operationalise this — trust long n-grams (cutoff six words on WSJ), distrust nuclei at the fringe. On WSJ this gives 2436 errors from 2495 distinct nuclei, about 97.6% precision. The closing outlook asks for the generalisation the method could not have in 2003: defining variation contexts by "more general properties than the words themselves".

Three papers extend it. [Dickinson & Meurers 2003 (TLT)](../pdfs/detecting_inconsistencies_treebanks.pdf) moves it to constituency by running once per nucleus length and labelling non-constituent occurrences NIL; precision drops to about 79%. [Errator](../pdfs/errator_tool_help_detect_annotation_errors.pdf) reformulates enumeration over **maximal repeats** via a generalized suffix tree in $O(n)$, and defines alignments for dependency and non-concatenative tokenization layers; this is the formulation later reimplementations follow. [Larson et al. 2020](../pdfs/inconsistencies_crowdsourced_slotfilling_annotations_typology_identification.pdf) adapts it to spans — slot plus $k$ tokens either side, majority vote — alongside a boundary format checker, and reports the trade-off starkly: pattern methods flag 13% of the data at precision 0.74, a CRF-agreement baseline flags 69% at precision 0.38.

### 2. Grouping by label or neighbourhood, measuring embedding geometry

[Larson et al. 2019](../pdfs/outlier_detection_improved_data_quality_diversity.pdf) scores an item by $\lVert \phi(x) - \mu_y \rVert_2$, its Euclidean distance to the mean embedding **of its own label class**, computed independently per class. Training-free, one hyperparameter (the cut-off). Two results transfer beyond the paper: performance collapses from MAP 0.69 on artificially injected errors to 0.37 on real ones, and on real errors sorting by sentence *length* beats every neural ranking. Their warning is that the artificial-noise protocol does not reproduce real errors. Borda count as a rank-combiner also originates here, not in the 2020 paper it is usually credited to.

[Grivas et al. 2020](../pdfs/cute_stroke_analysis_rule_neural_networkbased.pdf) retrieves the $k$ nearest training tokens in BlueBERT space, softmaxes over negative distances to get $p_{k\mathrm{NN}}$ over labels, and takes its entropy. This is the only construction in the set that fuses label distribution and embedding geometry into one number. Its status matters: it appears in an error-analysis section as a **plot** for spotting inconsistently annotated contexts, with no ranking experiment, no precision@k, and no comparison to other methods. It was formalised as a scorer later, by others.

### 3. Instance hardness and data complexity

A parallel literature, developed outside annotation quality, scores the same objects.

[Smith, Martinez & Giraud-Carrier](../pdfs/instance_level_analysis_data_complexity.pdf) define **kDN**, the fraction of an instance's $k$ nearest neighbours carrying a different label, together with disjunct size and class-purity measures. kDN is the closest published relative of the kNN-entropy construction and predates it.

[Lorena et al.](../pdfs/complex_classification_problem_survey_measuring_classification.pdf) survey the geometric measures: N1 (fraction of MST edges joining different classes), N2 (ratio of intra- to extra-class nearest-neighbour distance), N3 (leave-one-out 1-NN error), F1 (feature overlap). These are dataset-level by construction but decompose to instances.

[GeoHard](../pdfs/geohard_measuring_classwise_hardness_modelling_class.pdf) works at class level rather than item level, scoring hardness as intra-class spread plus inter-class proximity in semantic embedding space — the same two ingredients as the geometric measures above, applied to a class rather than a neighbourhood. [Torquette et al.](../pdfs/characterizing_instance_hardness_classification_regression_problems.pdf) unify instance-hardness meta-features across classification and regression and release them as a package.

### 4. The benchmark protocol

[Klie, Webber & Gurevych](../pdfs/annotation_error_detection_analyzing_past_present.pdf) reimplement 18 methods under one protocol across text, token and span labelling, and are the only source of head-to-head numbers for most of Sections 1–2. Their verdicts: weighted discrepancy beats label entropy but both lose to more intricate methods; label entropy mostly assigns zero for lack of surface-form overlap with differing labels; and vector-proximity methods — kNN entropy and mean distance — "perform sub-par across tasks and datasets", with the diagnosis that "in high-dimensional vector spaces, everything can appear equidistant". Mean distance scores $H = 0.08$. Their code is released as `nessie`; note that its per-instance masking of majority labels is an addition, absent from the type-level rankings the 2016 paper actually defines.

### 5. Outside the input budget — the ceiling, not competitors

[Confident Learning](../pdfs/confident_learning_estimating_uncertainty_dataset_labels.pdf) estimates the joint $Q_{\tilde y, y^\ast}$ between observed and true labels using per-class thresholds $t_j$, with recovery guarantees; it needs out-of-sample predicted probabilities. [Dataset cartography](../pdfs/dataset_cartography_mapping_diagnosing_datasets_training.pdf) needs training dynamics. [V-usable information](../pdfs/understanding_dataset_difficulty_vusable_information.pdf) needs a fitted model family. All three outperform the model-free class in the survey; all three require what the model-free class refuses to assume.

### 6. The confound

[Wisniewski & Yvon](../pdfs/bad_pos_taggers_crosscorpora_settings_evaluating.pdf) argue that cross-corpus tagging collapse — French UD error rates spanning 2.8% to 55.7% — is **dataset shift** from divergent annotation conventions, not covariate shift. Roughly 8–12% of repeats within any UD treebank are inconsistently annotated, and cross-treebank pairs are worse. Consequence for any transfer evaluation: part of what a difficulty measure appears to predict in the target domain is annotation divergence rather than model difficulty, and comparing in-domain against out-of-domain scores is unsound without correcting for it.

---

### Design axes

| Method | Grouping | Dispersion measured | Inputs | Output |
|---|---|---|---|---|
| Label Entropy | surface form | labels (entropy, ascending) | labels | type ranking |
| Weighted Discrepancy | surface form | labels (range, freq-scaled) | labels | type ranking |
| Variation n-grams | recurring n-gram | labels (any disagreement) | labels + corpus | boolean flag |
| Mean Distance | label class | embedding geometry | labels + encoder | item score |
| kNN Entropy | k-neighbourhood | labels | labels + encoder | item score |
| kDN | k-neighbourhood | labels | labels + features | item score |
| N1 / N2 / N3 | neighbourhood / MST | geometry | labels + features | item score |
| GeoHard | label class | geometry, intra + inter | labels + encoder | class score |
| Confident Learning | label class | predicted probabilities | trained model | item score |

Two gaps are visible in the table. Nothing groups by surface form *and* measures geometry. And every geometric method groups by label class or by neighbourhood — that is, geometry either defines the group or is measured over a group defined without reference to the type.
