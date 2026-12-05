---
slug: iclr_vibe
papers: [sparse_autoencoders_highly_interpretable_features_language, scaling_evaluating_sparse_autoencoders, sparse_feature_circuits_discovering_editing_interpretable, sparse_autoencoders_canonical_units_analysis, language_model_features_onedimensionally_linear, geometry_categorical_hierarchical_concepts_large_language, function_vectors_large_language_models, interpreting_clips_image_representation_textbased_decomposition, token_merging_vit_faster, selective_attention_improves_transformer]
---

## The ICLR Vibe: How Representation-Interpretation Papers Are Built There

This topic file is deliberately unlike the others in the bank: it is not a synthesis of a research area but a style study. The ten papers behind it — eight from the "visualization or interpretation of learned representations" area and two token-selection papers ([ToMe](../pdfs/token_merging_vit_faster.pdf), [Selective Attention](../pdfs/selective_attention_improves_transformer.pdf)) — were chosen as recent, well-received ICLR work close in spirit to input-level probing of sentence encoders. The question throughout: what do these papers *do* that makes them ICLR papers, and what do they conspicuously *not* do?

### What counts as a contribution

The consistent pattern is that the contribution is an **object or a mechanism, not a score**. [Function Vectors](../pdfs/function_vectors_large_language_models.pdf) delivers a portable vector that *is* a task; [Park et al.](../pdfs/geometry_categorical_hierarchical_concepts_large_language.pdf) delivers a geometry (simplices for categories, orthogonality for hierarchy); [Engels et al.](../pdfs/language_model_features_onedimensionally_linear.pdf) delivers circular features; the SAE line delivers a dictionary basis. Nobody's headline claim is "we improve X by Y points". Benchmarks appear only in a supporting role, as evidence that the object is real. A paper whose framing is "here is a thing that exists inside the model, here is how we found it, here is proof it matters causally" is playing the ICLR game; a paper whose framing is "our method beats baselines on task X" is playing a different one.

### Formalize, then falsify

The strongest analysis papers open with a **crisp formal definition that makes the claim falsifiable**. Engels et al. define irreducible multi-dimensional features with measurable separability/mixture indices before showing a single circle. Park et al. define vector representations of concepts and derive orthogonality *predictions* that WordNet data could have refuted. This is the register ICLR reviewers reward: math that sets up a test, not math as decoration. The Selector paper's "representation-preserving salience" definition is already in this register — the ICLR move is to put the definition first and treat everything downstream as its empirical test.

### The standard of evidence is causal/interventionist

Correlational probing alone is treated as weak. Every interpretation paper here closes the loop with an intervention: patching function vectors into zero-shot prompts, rotating activations inside circular subspaces, ablating features ([SHIFT](../pdfs/sparse_feature_circuits_discovering_editing_interpretable.pdf)) or heads ([TextSpan](../pdfs/interpreting_clips_image_representation_textbased_decomposition.pdf)) and watching behaviour change as predicted. "We removed it and the predicted thing happened" is the currency. An input-level selector has a natural version of this: re-encoding from selected tokens *is* an intervention — the framing should say so explicitly.

### Applications are corollaries, not motivations

None of these papers apologises for lacking practicality, and several derive applications almost as afterthoughts: CLIP decomposition "happens to" give zero-shot segmentation and spurious-cue removal; sparse feature circuits "happen to" give classifier debiasing; Selective Attention's understanding of context redundancy "happens to" give 47x KV-cache savings. The rhetorical order is inverted relative to *ACL: understanding first, utility as a demonstration that the understanding is correct. A one-section application (e.g. cheaper re-encoding at near-full STS performance) placed *after* the analysis reads as strength; the same experiment placed up front as motivation reads as a weak systems paper.

### Negative results and tool-building are first-class

[SAEs Do Not Find Canonical Units](../pdfs/sparse_autoencoders_canonical_units_analysis.pdf) is a pure negative result about the community's favourite method — accepted because the refutation comes packaged with reusable instruments (stitching, meta-SAEs) and an interactive dashboard. Similarly, [Scaling SAEs](../pdfs/scaling_evaluating_sparse_autoencoders.pdf) is substantially a *measurement* paper: cleaner knob (TopK), scaling laws, and a battery of evaluation metrics beyond the loss being optimised. The lesson: methodological self-scrutiny, multi-metric evaluation protocols, and released tooling are contributions in themselves at ICLR, where at *ACL they often read as "analysis only".

### Scale and engineering credibility

Even the science-flavoured papers signal engineering seriousness: GPT-4-scale SAE training, 40B tokens, Gemma/LLaMA/Mistral validation across model families, throughput numbers measured on real hardware ([ToMe](../pdfs/token_merging_vit_faster.pdf)). Multi-model, multi-scale validation substitutes for multi-dataset validation. A single frozen SBERT would be considered thin; SBERT + E5 + a decoder LM (as the Selector paper already has with Pythia) is the expected shape — the cross-encoder generality should be foregrounded, not buried.

### Presentation norms

Titles are declarative claims or named artifacts ("Not All Language Model Features Are One-Dimensionally Linear", "Token Merging: Your ViT But Faster"), not descriptions of activity. Abstracts state what was found, not what was investigated. Figures 1 are conceptual diagrams of the *claim*, not pipeline flowcharts. Limitations sections are candid and specific (Leask et al. essentially wrote a paper-length limitation of their own subfield). And parameter-free / label-free / training-free minimalism ([Selective Attention](../pdfs/selective_attention_improves_transformer.pdf), ToMe) is prized: the fewer moving parts between the idea and the result, the better the paper reads.

### Summary table

| Paper | Year | Contribution type | Evidence standard | Application role |
|---|---|---|---|---|
| [SAEs Find Interpretable Features](../pdfs/sparse_autoencoders_highly_interpretable_features_language.pdf) | 2024 | New basis (dictionary) | Autointerp + targeted ablation | None claimed |
| [Scaling & Evaluating SAEs](../pdfs/scaling_evaluating_sparse_autoencoders.pdf) | 2025 | Recipe + scaling laws + metrics | Multi-metric protocol | None claimed |
| [Sparse Feature Circuits](../pdfs/sparse_feature_circuits_discovering_editing_interpretable.pdf) | 2025 | Causal graphs over features | Attribution + ablation | Debiasing (corollary) |
| [SAEs Not Canonical](../pdfs/sparse_autoencoders_canonical_units_analysis.pdf) | 2025 | Negative result + tools | Stitching / meta-SAE tests | None claimed |
| [Not All Features Linear](../pdfs/language_model_features_onedimensionally_linear.pdf) | 2025 | Formal definition + discovered objects | Subspace intervention | None claimed |
| [Geometry of Concepts](../pdfs/geometry_categorical_hierarchical_concepts_large_language.pdf) | 2025 | Geometric theory | Falsifiable predictions vs WordNet | None claimed |
| [Function Vectors](../pdfs/function_vectors_large_language_models.pdf) | 2024 | Portable causal object | Causal mediation + patching | Task steering (corollary) |
| [Interpreting CLIP](../pdfs/interpreting_clips_image_representation_textbased_decomposition.pdf) | 2024 | Exact decomposition + naming | Head ablation, retrieval | Segmentation, debiasing (corollary) |
| [Token Merging](../pdfs/token_merging_vit_faster.pdf) | 2023 | Training-free mechanism | Throughput/accuracy frontier | Central but minimal |
| [Selective Attention](../pdfs/selective_attention_improves_transformer.pdf) | 2025 | Parameter-free mechanism | PPL across scales + visualised F | KV pruning (corollary) |

### Design axes: ICLR analysis papers vs. *ACL analysis papers

Across the sample, the axes that separate the two cultures: **unit of study** (representations and mechanisms vs. tasks and linguistic categories); **evidence** (intervention/causal patching vs. correlation with annotations); **breadth** (many models, one phenomenon vs. many datasets, one model); **math's role** (definitions that generate testable predictions vs. notation describing a pipeline); **practicality** (corollary demonstrations vs. required motivation); **tone** (confident claims about what exists in the network vs. hedged claims about what correlates with labels). For a token-budget probe of sentence encoders, the translation is direct: lead with the definition of representation-preserving salience, treat filtered re-encoding as the intervention, report the token-label analysis as discovered structure of the embedding space (not as an NLU evaluation), demote STS to evidence, and let one efficiency corollary close the paper.
