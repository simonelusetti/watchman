---
slug: scorer_performance_by_dependency
papers: [annotation_error_detection_analyzing_past_present, geohard_measuring_classwise_hardness_modelling_class, inconsistency_detection_semantic_annotation, detecting_errors_partofspeech_annotation, outlier_detection_improved_data_quality_diversity, cute_stroke_analysis_rule_neural_networkbased, confident_learning_estimating_uncertainty_dataset_labels, dataset_cartography_mapping_diagnosing_datasets_training]
---

## Published scorer performance, grouped by what the method depends on

All figures below were read off the source PDFs, not from secondary summaries.

### How the numbers are computed

There are **two protocols** here and their numbers must never be put in the same column.

**Protocol A — Klie, Webber & Gurevych (2023), Table 3.** Target: **annotation errors**. Nine datasets spanning text, token and span labelling (ATIS, IMDb, SST, GUM, Plank, Companies, CoNLL, Flights, Forex), some with injected noise, some with real errors. Each method is run under 10-fold cross-validation; all methods on a fold share the same model weights. Flaggers emit booleans and are scored by **F1**; scorers emit rankings and are scored by **average precision (AP)**, computed with `pytrec_eval`. The reported $H$ is the **harmonic mean of that metric across all nine datasets**. Because flaggers are aggregated over F1 and scorers over AP, a flagger's $H$ and a scorer's $H$ are not comparable to each other — only within a block. The authors explicitly reject ROC AUC for this task as it overestimates on imbalanced data.

**Protocol B — GeoHard (Cai et al. 2024), Table 2.** Target: **class-wise hardness**. Eight datasets, five sentiment and three NLI. The reference is per-class F1 of a fine-tuned RoBERTa-Large averaged over 3 runs, with classes balanced by subsampling first. Per dataset, Pearson is computed between the metric's per-class values and those per-class F1 values; the eight **signed** correlations are then averaged and the absolute value taken.

Three things about Protocol B govern how much weight its numbers carry. Every dataset is reduced to **three classes** — sentiment is normalised to Positive/Neutral/Negative, NLI is Entailment/Neutral/Contradiction — so **every correlation is a Pearson over three points**, where $|r|$ near 1 is close to unavoidable. Individual baselines do reach $|r| > 0.99$ on single datasets; they score badly only because their sign flips between datasets and step 4 averages signed values, so the metric is really testing *directional consistency across datasets*, not goodness of fit. And the reported $\pm$ is the **variance** across datasets, not the standard deviation — GeoHard's eight values have variance 0.0262 as printed, but standard deviation 0.16.

Neither protocol measures what a per-token-type difficulty score would need to be measured on. Protocol A has the right inputs but scores annotation errors with a retrieval metric; Protocol B has the right target and metric but only a handful of items per correlation, on sentence-level tasks.

---

### 1. Model-dependent — needs a task-trained model, its probabilities, or its training dynamics

| Method | What it needs | Protocol A, $H$ |
|---|---|---|
| Retag (RE) | model predictions | 0.49 flagger |
| Label Aggregation (LA) | several models | 0.48 flagger |
| Diverse Ensemble (DE) | several models | 0.45 flagger |
| Confident Learning (CL) | out-of-sample probabilities | 0.39 flagger |
| Projection Ensemble (PE) | several models | 0.36 flagger |
| Item Response Theory (IRT) | several models | 0.00 flagger |
| Leitner Spotter (LS) | training dynamics | **0.46 scorer** |
| Classification Uncertainty (CU) | probabilities | 0.41 scorer |
| Borda Count (BC) | aggregates model-based scorers | 0.41 scorer |
| Datamap Confidence (DM) | training dynamics | 0.36 scorer |
| Curriculum Spotter (CS) | training dynamics | 0.33 scorer |
| Dropout Uncertainty (DU) | model + MC dropout | 0.08 scorer |
| Prediction Margin (PM) | probabilities | 0.08 scorer |

Protocol B: Sensitivity Analysis (needs a fine-tuned RoBERTa-Large) 0.256; Thrust (needs a fine-tuned Flan-T5-Large) 0.290.

### 2. Label-dependent — needs only labels and surface forms, no encoder

| Method | What it needs | Protocol A, $H$ |
|---|---|---|
| Weighted Discrepancy (WD) | label counts per surface form | 0.20 scorer |
| Label Entropy (LE) | label counts per surface form | 0.18 scorer |
| Variation n-Grams (VN) | labels + recurring n-grams | 0.08 flagger |

LE is defined by [Hollenstein et al.](../pdfs/inconsistency_detection_semantic_annotation.pdf) as an **ascending** entropy ranking, so its score is oriented as $-H$ — low entropy means high suspicion. VN is a flagger, so its 0.08 is a harmonic mean of F1 and does not sit on the same scale as the two above it.

### 3. Encoder-dependent — needs a frozen encoder plus labels, no task-trained model

| Method | What it needs | Protocol A, $H$ | Protocol B, $r$ |
|---|---|---|---|
| k-Nearest Neighbour Entropy (KNN) | encoder + labels | 0.12 scorer | — |
| Mean Distance (MD) | encoder + labels | 0.08 scorer | — |
| Spread | sentence encoder + few-shot set | — | 0.290 |
| GeoHard | sentence encoder + labels | — | **0.885** |
| GeoHard-Inter alone | sentence encoder + labels | — | 0.797 |
| GeoHard-Intra alone | sentence encoder + labels | — | 0.736 |

Under Protocol A the two encoder-dependent methods are the **worst two scorers in the survey**, below every label-only method. The authors' diagnosis: "In high-dimensional vector spaces, everything can appear equidistant (curse of dimensionality)." They also record two provenance facts — Grivas et al. "do not report quantitative results" for KNN, and Larson et al.'s code and data for MD "are not available anymore", so the survey could not reproduce the originally reported figures.

GeoHard's 0.885 comes from the other protocol and is not a rebuttal of that. It differs in three ways that all make its task easier: it scores classes rather than items, its correlations are over three points, and it computes geometry after **UMAP reduction to five dimensions** rather than in the raw encoder space — which is a direct response to the equidistance problem. Its combination rule is an unweighted sum, $H_{\text{GeoHard}} = H_{\text{intra}} + H_{\text{inter}}$, with no fitted coefficients, and it beats both of its own components.

One further distinction inside this section. KNN and MD take **token-level contextual states** — one vector per token occurrence. GeoHard and Spread require a **sentence encoder** — one vector per instance: "a sentence encoder is therefore required, which maps a sentence to a vector with a dimension $E$". The three encoders GeoHard reports are E5-large-v2, GTE-large and BGE-large-en-v1.5, all contrastively trained for retrieval; no plain token-level encoder is tested. The constraint is load-bearing rather than incidental — because E5 "is trained to capture uni-sentence semantics", NLI pairs had to be concatenated with six different conjunctive phrases and the results averaged over them. Note also that "training-free" refers to the task model: UMAP is still fitted on the data, without labels.

---

### What no published number covers

Nothing here reports rank correlation against per-item model difficulty, at token or type granularity, for a sequence labelling task, using only a frozen encoder and labels. Protocol A is the right input regime with the wrong target; Protocol B is the right target with a granularity of three points per dataset.
