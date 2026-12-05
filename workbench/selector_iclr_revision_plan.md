---
slug: selector_iclr_revision_plan
papers: [sparse_autoencoders_highly_interpretable_features_language, scaling_evaluating_sparse_autoencoders, sparse_feature_circuits_discovering_editing_interpretable, sparse_autoencoders_canonical_units_analysis, language_model_features_onedimensionally_linear, geometry_categorical_hierarchical_concepts_large_language, function_vectors_large_language_models, interpreting_clips_image_representation_textbased_decomposition, token_merging_vit_faster, selective_attention_improves_transformer]
---

## Revision Plan v2: Splitting "No Checked Baggage" into Two Papers

Advisory document, not a synthesis. Supersedes the single-paper plan of v1. Grounded in the norms catalogued in [the ICLR vibe file](./iclr_vibe.md) and in the discussion history summarised below.

### How we got here

The paper was rejected at EMNLP 2026, with reviews centred on lack of practicality. Venue analysis pointed to ICLR (topic area: *visualization or interpretation of learned representations*) as the natural A* home: analysis work there is judged on insight, applications are corollaries, and "no downstream utility" is not an objection. Constraints: ICLR submissions are 9 pages of single-column main text (10 at camera-ready), references and appendices unlimited, strictly enforced; ICLR 2027 deadlines are abstract Sept 19 / full paper Sept 24, 2026.

A first revision plan treated the submission as one paper and prescribed reframing plus new baselines. Discussion then surfaced a deeper structural problem: reviewers (and every fresh reader) latch onto the STS-B sufficiency result as the paper's main event, when it was intended as a sanity check. The paper actually contains three findings ("meats"): (1) sentences keep their embedding-relevant content under very heavy token filtering; (2) encoders are biased toward specific semantic structures, and differ systematically from one another; (3) the implication that when an encoder's preferences align strongly with a label class — in either direction — the concept "is there" in the encoder, recoverable and analysable. Meat 1 is expandable into a standalone paper (further unreported findings exist); meats 2+3 are their own coherent line, with 3 needing the most new space.

The verdict on presenting meat 1 as "just a check": not fully possible. A result as striking as "≈40% of tokens recover full similarity behavior" cannot be defused by prose placement; anchoring it to prior redundancy literature and scoping it explicitly halves the risk of a "why isn't this the paper?" review but does not eliminate it — the result is more surprising than the citations can absorb. Hence the split, with one requirement added: the two papers must be **independent**, not a tool-paper/science-paper chain, because (a) the supervisor's priority is what is here called paper B, which will be written first, and (b) both may end up under review simultaneously (legitimate — they are different works; each must simply satisfy each venue's dual-submission policy *individually*). Independence is achieved by giving paper B a validation protocol that never touches STS-B or any external gold-labelled benchmark, so B makes no claim that belongs to A and cites A for nothing.

### The split

**Paper B (active, supervisor-priority): "What matters to an encoder?"** Meats 2+3. The selector is presented as an instrument, validated internally (protocol below), and all space goes to encoder biases and their implications. Target: ICLR 2027 if the timeline holds (topic area: interpretation of learned representations); the concept/label angle also plays well at ACL 2027 via ARR as fallback.

**Paper A (parked): the redundancy paper.** Meat 1 as headline: sentence embeddings are recoverable from a fraction of their tokens. Owns the STS-B protocol, the unreported redundancy findings, attribution/TF-IDF baselines, the compression/efficiency implications, and the encoder-scale axis. Written second; venue decided later (ICLR 2028 cycle, NeurIPS, or *ACL — the practicality angle actually helps at *ACL).

---

## Paper B plan

### B1. Framing

One question: *what does an encoder treat as load-bearing for its own sentence representation, and what does that reveal about the concepts it encodes?* Structure: definition of representation-preserving salience first (formalize-then-falsify), selector as instrument, half-page internal validation, then the two results sections — encoder biases (meat 2, the descriptive core, best figures) and concept recovery (meat 3, the payoff). STS-B appears nowhere in the main text. Abstract is a single paragraph, findings-first. Section headings state claims, not dataset names ("Entities anchor embeddings across encoders", "Human rationales are not what encoders keep"). Figure 1 diagrams the claim (one sentence, tokens sized by salience under three encoders, disagreements highlighted), not the pipeline. Title in the declarative register, e.g. "Named Entities Anchor Sentence Embeddings, Sentiment Rationales Do Not", or "What Sentence Encoders Keep: Token Salience Reveals Encoder-Specific Concepts".

### B2. Internal validation protocol (replaces the STS-B check)

Notation from the paper: encoder $e = P \circ T$, sentence $\mathbf{x} = (x_1,\dots,x_N)$, filtered embedding $\tilde{e}(\mathbf{g}) = P(\mathbf{g} \odot T(\mathbf{g} \odot \mathbf{x}))$ for hard mask $\mathbf{g}$. Drift:

$$\delta(\mathbf{x}, \mathbf{g}) = 1 - \cos\big(e(\mathbf{x}),\, \tilde{e}(\mathbf{g})\big)$$

All three checks live in embedding space; no gold labels anywhere. Design rationale: what made the old check headline-prone was the external human-judgment benchmark, which upgraded "the embedding is preserved" to "the *meaning* is preserved". Self-referential validation cannot be mistaken for a suppressed finding — no reviewer asks why "the training objective generalises and beats counterfactual rankings" isn't its own paper.

**Check 1 — Counterfactual-ranking faithfulness (deletion/insertion → drift-AOPC).** The selector induces a permutation $\pi_S$ of tokens by decreasing salience; counterfactuals are a random permutation $\pi_R$ (averaged over $M$ draws) and the inverted ranking $\pi_I$. For permutation $\pi$ and retention $\rho$, $\mathbf{g}_\pi(\rho)$ keeps the top $k = \max(1, \lceil \rho N \rceil)$ tokens. Sufficiency curve: $\rho \mapsto \mathbb{E}_{\mathbf{x}}[\delta(\mathbf{x}, \mathbf{g}_\pi(\rho))]$ (keep the allegedly important tokens; drift should be small). Comprehensiveness curve: same with the complement mask $\bar{\mathbf{g}}_\pi(\rho)$ (delete them; drift should be large). Summarised as areas over the retention grid $\mathcal{R}$:

$$\mathrm{AOPC}_{\text{suf}}(\pi) = \tfrac{1}{|\mathcal{R}|} \textstyle\sum_{\rho \in \mathcal{R}} \mathbb{E}_{\mathbf{x}}\big[\delta(\mathbf{x}, \mathbf{g}_\pi(\rho))\big], \qquad \mathrm{AOPC}_{\text{com}}(\pi) = \tfrac{1}{|\mathcal{R}|} \textstyle\sum_{\rho \in \mathcal{R}} \mathbb{E}_{\mathbf{x}}\big[\delta(\mathbf{x}, \bar{\mathbf{g}}_\pi(\rho))\big]$$

Reported quantity — the normalized faithfulness gap (NAOPC-style, making encoders comparable since raw drift scales differ):

$$\Phi = \frac{\mathrm{AOPC}_{\text{suf}}(\pi_R) - \mathrm{AOPC}_{\text{suf}}(\pi_S)}{\mathrm{AOPC}_{\text{suf}}(\pi_R) - \mathrm{AOPC}_{\text{suf}}(\pi^*)} \in [0,1]$$

with $\pi^*$ an oracle/lower-bound reference (greedy per-sentence oracle, or the inverted ranking on the comprehensiveness side). The check is the ordering $\mathrm{AOPC}(\pi_S) < \mathrm{AOPC}(\pi_R) < \mathrm{AOPC}(\pi_I)$ plus a large $\Phi$. Deliberate property: only *differences* between rankings are shown, never absolute drift at a given $\rho$ — so the redundancy headline structurally cannot appear. Citations: deletion/insertion tests, ERASER sufficiency/comprehensiveness (already cited), Normalized AOPC (arXiv 2408.08137).

**Check 2 — Randomization sanity checks (Adebayo-style).** Let $S[e]$ be the selector trained against encoder $e$, with rankings $\pi_{S[e]}(\mathbf{x})$. Model-randomization: replace $e$ by re-initialised $e_0$. Data-randomization: train on token-shuffled sentences (unigram statistics preserved, syntax destroyed). Statistics:

$$\tau_{\text{model}} = \mathbb{E}_{\mathbf{x}}\big[\tau_K\big(\pi_{S[e]}(\mathbf{x}), \pi_{S[e_0]}(\mathbf{x})\big)\big], \qquad \Phi[e_0]$$

Predictions to verify: $\tau_{\text{model}} \approx 0$ and $\Phi[e_0] \approx 0$ — preferences vanish when there is nothing learned to preserve. This is the canonical "not a meaningless filter" test (Sanity Checks for Saliency Maps, NeurIPS 2018); Hewitt & Liang's probing *selectivity* is the same logic as a difference — $\Phi[e] - \Phi[e_0]$ can serve as the section's single headline number.

**Check 3 — Stability.** Selectors $S^{(1)},\dots,S^{(m)}$ over seeds (optionally training corpora, absorbing the old §5.5 as a robustness note):

$$\bar{\tau} = \tfrac{2}{m(m-1)} \textstyle\sum_{a<b} \mathbb{E}_{\mathbf{x}}\big[\tau_K(\pi_{S^{(a)}}, \pi_{S^{(b)}})\big], \qquad \bar{J}(\rho) = \mathbb{E}\Big[\tfrac{|K_a(\rho) \cap K_b(\rho)|}{|K_a(\rho) \cup K_b(\rho)|}\Big]$$

with $\bar{J}$ the top-$k$ set overlap at the retention rates the bias analysis actually uses, and $\tau_{\text{model}}$ from Check 2 as the null floor. High $\bar{\tau}$ certifies the bias results are encoder properties, not run artifacts.

Footprint: three numbers per encoder ($\Phi \uparrow$, $\Phi[e_0] \downarrow$, $\bar{\tau} \uparrow$) with CIs — one table, one paragraph, half a page. Queue Adebayo et al. 2018, Hewitt & Liang 2019, and Normalized AOPC into the bank as the citation backbone.

### B3. Core experiments

**Meat 2 upgrades.** Replace raw χ² heatmaps with effect sizes (Cramér's V or selection-rate ratios) — χ² grows with corpus size, so colour scales are not cross-dataset comparable; keep significance as markers, add multiple-comparison correction. Frequency/IDF confound control: entities are rare tokens, and frequency artefacts in embedding geometry are documented ([rogue dimensions](../pdfs/all_bark_no_bite_rogue_dimensions.pdf), sticky tokens — already cited); show the entity preference survives conditioning on token frequency (effect sizes within frequency bins, or logistic regression of selection on label with log-frequency covariate). Without this, "the selector keeps rare tokens" explains the entity result.

**Meat 3 experiment (the paper-making addition).** The operational claim has a logical gap: the *selector* makes the selections, so systematic selection by label directly proves only that the category is readable from the encoder's token features — which probing already knows. The novel claim is that the category is *used* in determining what the sentence embedding preserves. Close the gap with a decodability bridge: for each label class $\ell$, correlate selection–label alignment strength (the effect size from meat 2) with the linear decodability of $\ell$ from the *final sentence embedding* (probe accuracy/AUC). If classes the selector treats systematically are exactly the classes recoverable from the embedding — and rationales fail both — meat 3 becomes a measured relationship between selection behavior and information content. Optional causal supplement: targeted deletion of entity tokens vs frequency-matched controls, measuring drift, making "entities are load-bearing" interventional.

**Hygiene.** Check 2 doubles as the random-encoder control the probing literature expects. If space allows, one paragraph relating selector rankings to attribution methods is a service to the reader, but full attribution baselines belong to paper A — in B they would re-open the sufficiency-competition frame.

### B4. Paper B priorities

| # | Item | Cost | Risk if skipped |
|---|---|---|---|
| 1 | Internal validation protocol (B2, all three checks) | ~1 wk | Fatal: STS-B baggage returns, or selector unvalidated |
| 2 | Effect sizes + frequency control | days | Fatal for meat 2's credibility |
| 3 | Decodability experiment (meat 3) | 1–2 wks | Meat 3 must retreat to discussion-as-hypothesis; never in abstract |
| 4 | Reframe: definition-first, claim headings, claim figure, retitle | days | High: EMNLP structural misreading recurs |
| 5 | Causal deletion supplement | ~1 wk | Medium: "correlational only" |
| 6 | Typos/template: "Fianlly", "Datasetx", WikiANN/CoNLL naming, "To be noted", axis labels, figure fonts, ICLR style | days | Low, compounding |

---

## Paper A plan (parked, sketch only)

Headline: sentence embeddings are recoverable from a small fraction of tokens; the redundancy is structured, transferable, and exploitable. Owns: the STS-B sufficiency protocol and cross-corpus transfer as *findings*; the unreported redundancy results; attribution + TF-IDF baselines under the identical mask-and-re-encode protocol (integrated Jacobians: [Möller et al.](../pdfs/attribution_method_siamese_encoders.pdf), [off-the-shelf variant](../pdfs/approximate_attributions_offtheshelf_siamese_transformers.pdf)); the encoder-scale axis (add a modern high-MTEB embedder, e.g. [NV-Embed-class](../pdfs/nvembed_improved_techniques_training_llms_generalist.pdf); prize plot: minimal ρ for 95% of full-sentence Spearman vs model size); and the efficiency corollary (retrieval at ρ ∈ {0.3, 0.5}, index-size/wall-clock savings) placed last, applications-as-corollary. Method section can reuse the selector description; since B no longer claims any sufficiency result, there is no contribution overlap. Title in the declarative register: "Sentence Embeddings Are Recoverable from a Fraction of Their Tokens".

## Standing style rules (from the vibe file, apply to both)

Lead with the finding, not the tool. Definition first, everything downstream its test. Interventions over correlations. Applications after analysis, never as motivation. Negative cells in results tables are findings, not embarrassments. Candid limitations read ICLR-native. Declarative titles. Claim-diagrams as Figure 1. Effect sizes over test statistics.
