---
slug: token_interaction_direct_competitors
papers: [perturbed_masking_parameterfree_probing_analyzing_interpreting, measuring_mixing_contextual_information_transformer, explaining_transformers_use_context_build_predictions, information_flow_routes_automatically_interpreting_language, analyzing_source_target_contributions_predictions_neural, attention_weight_analyzing_transformers_vector_norms, incorporating_residual_normalization_layers_analysis_masked, quantifying_attention_flow_transformers, primer_inner_workings_transformerbased_language_models, pretrained_language_models_aware_phrases_simple, emergent_linguistic_structure_artificial_neural_networks, structural_probe_finding_syntax_word_representations, what_does_bert_look_analysis_berts]
---

## Token Interaction: measuring it label-free from a frozen encoder

### The filter

A paper is a **direct competitor** if it produces, from a frozen encoder and unlabelled text, a structure describing **how positions in a sequence depend on one another**. No task labels, no fine-tuning, no architectural modification. The output must be relational — a matrix, a graph, or a tree over positions — rather than a scalar per token or per corpus.

That is the proposed novel object, so this file is the novelty check. Everything requiring a trained task head, or measuring interaction in a non-sequential feature space, is in the [companion file](./feature_interaction_related_machinery.md).

**The verdict up front, because it is not comfortable.** The measurement primitive is **not novel**. [Perturbed Masking](../pdfs/perturbed_masking_parameterfree_probing_analyzing_interpreting.pdf) computes a token-by-token dependency matrix by double masking, label-free and parameter-free, and was published at ACL 2020. The contribution-decomposition line does the same thing through the algebra of the forward pass rather than by intervention. What none of them does is connect the resulting structure to **downstream task outcomes** — the identical gap found in the label-free geometry literature, reappearing one level up.

---

## 1. The intervention route

### [Perturbed Masking](../pdfs/perturbed_masking_parameterfree_probing_analyzing_interpreting.pdf) — Wu, Chen, Kao, Liu (ACL 2020)

**Read this one first.** It is the closest published work to the proposed object.

The construction is two-stage masking. For a sentence $\mathbf{x}$ and encoder $H_\theta$, first mask position $i$ and record $H_\theta(\mathbf{x}\setminus\{x_i\})_i$; then additionally mask $j$ and record $H_\theta(\mathbf{x}\setminus\{x_i,x_j\})_i$. The **impact** of $j$ on $i$ is the distance between them:

$$f(x_i, x_j) = d\Big(H_\theta(\mathbf{x}\setminus\{x_i\})_i,\; H_\theta(\mathbf{x}\setminus\{x_i,x_j\})_i\Big).$$

Sweeping both indices gives an impact matrix $\mathcal{F} \in \mathbb{R}^{T\times T}$. The double masking is the design detail worth noting: masking $x_i$ first removes the token's own identity, so what is measured is the dependence of *position* $i$'s contextualisation on $j$, not the token's self-contribution.

Trees are then decoded from the matrix by Eisner's algorithm (projective dependencies) or top-down splitting (constituency), and evaluated against gold parses in English and multilingually, beating right-branching and random baselines substantially.

**Where it stops, and this is the whole opening.**

*It is validated against syntax, not against task outcomes.* The matrix is judged by how well the trees decoded from it match treebank annotations. Whether a sentence with a high-entropy impact matrix is harder to tag, or whether an encoder with more concentrated impact matrices transfers better, is never asked.

*It is per-sentence.* Every sentence yields its own matrix, and nothing aggregates them into a statistic characterising an encoder or a corpus. There is no analogue of RankMe's "one number per encoder" on this side of the literature.

*It is strictly pairwise.* Only $|S| = 2$ is computed. The interaction-order literature (companion file) argues that the interesting failures live at intermediate order, which a pairwise matrix cannot see.

*It measures on raw representations with Euclidean distance.* No whitening, no standardisation — so the rogue-dimension objection applies directly, and the matrix is partly a report about 1–3 coordinates.

*It masks with the mask token.* That is a specific and consequential choice of counterfactual, and the off-distribution objection (companion file) applies.

Each of those is a live gap. None of them is "nobody has measured token dependency label-free."

### [Are Pre-trained Language Models Aware of Phrases?](../pdfs/pretrained_language_models_aware_phrases_simple.pdf) — Kim, Choi, Edmiston, Lee (ICLR 2020)

The cheap alternative to masking. Rather than intervening, it defines a **syntactic distance** between *adjacent* positions only — either a divergence between their attention distributions (Jensen–Shannon, Hellinger) or a vector distance between hidden states — and decodes a tree by recursively splitting at the maximum.

Zero training, zero parameters, one forward pass. Competitive with trained unsupervised parsers, with middle layers carrying the most constituency signal.

**Why it matters as a baseline.** It is $O(T)$ rather than $O(T^2)$ and requires no intervention at all, yet recovers a nontrivial amount of hierarchical structure. Any interventional method costing $T^2$ forward passes has to beat this, and "we compute more than adjacency" is not by itself an argument that the extra computation buys anything.

---

## 2. The decomposition route

A structurally different answer to the same question: instead of perturbing the input and observing the change, decompose the forward pass algebraically into per-source contributions. No intervention, no off-distribution inputs, but also no counterfactual guarantee.

### [Attention is Not Only a Weight](../pdfs/attention_weight_analyzing_transformers_vector_norms.pdf) — Kobayashi et al. (EMNLP 2020)

Attention computes $\mathbf{y}_i = \sum_j \alpha_{i,j}\mathbf{v}(\mathbf{x}_j)$, but every attention-based analysis reads influence off the scalar $\alpha_{i,j}$ and ignores $\|\mathbf{v}(\mathbf{x}_j)\|$. The proposed measure is the norm of the weighted vector, $\alpha_{i,j}\|\mathbf{v}(\mathbf{x}_j)\|$.

**The finding that reframes a decade of attention analysis.** BERT's large attention weights on `[CLS]`, `[SEP]`, punctuation and stopwords coincide with **small value-vector norms**. Under the norm measure those contributions largely vanish. The model is parking probability mass on tokens it has arranged to contribute nothing — an explicit cancelling mechanism that reading weights alone hides entirely. On machine translation the norm measure aligns with word alignment far better than raw weights.

### [Incorporating Residual and Normalization Layers](../pdfs/incorporating_residual_normalization_layers_analysis_masked.pdf) — Kobayashi et al. (EMNLP 2021)

Extends the decomposition to the whole sublayer. Layer normalization is affine given its statistics so it distributes over sums, and the residual adds the position's own vector, giving

$$\mathbf{\tilde y}_i = \sum_j \mathrm{LN}\big(\alpha_{i,j} f(\mathbf{x}_j)\big) + \mathrm{LN}(\mathbf{x}_i).$$

**Two results that constrain any interaction measurement.** The **residual term is typically the largest single contribution by a wide margin** — a sublayer mostly preserves the current representation and edits it slightly — so analyses reading only attention systematically overstate cross-token mixing. And normalization further attenuates contributions from frequent tokens, compounding the value-norm effect: attention to separators and stopwords is cancelled twice.

### [ALTI — Measuring the Mixing of Contextual Information](../pdfs/measuring_mixing_contextual_information_transformer.pdf) — Ferrando, Gállego, Costa-jussà (EMNLP 2022)

Completes the programme. The layer output decomposes as $\mathbf{\tilde x}_i = \sum_j T_i(\mathbf{x}_j)$ with $T_i(\mathbf{x}_j) = \alpha_{i,j}f(\mathbf{x}_j) + \delta_{ij}\mathbf{x}_i$, and contribution is measured by distance to the output, $c_{i,j} = -\|\mathbf{\tilde x}_i - T_i(\mathbf{x}_j)\|$, normalised over $j$.

Because contributions are per-layer matrices they **compose by multiplication across depth** — the rollout idea from [attention flow](../pdfs/quantifying_attention_flow_transformers.pdf), applied to contributions rather than weights. This yields input attributions from any intermediate state, outperforming attention weights, rollout and gradient saliency on faithfulness tests.

**This is the decomposition-route analogue of Perturbed Masking's matrix, and it is cheaper**: one forward pass with instrumentation, versus $O(T^2)$ masked forward passes.

### [Explaining How Transformers Use Context](../pdfs/explaining_transformers_use_context_build_predictions.pdf) and [Information Flow Routes](../pdfs/information_flow_routes_automatically_interpreting_language.pdf) — Ferrando et al. (2023, 2024)

The first terminates the decomposition in **vocabulary space**: since the unembedding is linear, each head's contribution to the logit of the predicted token is an inner product with $\mathbf{u}_w$, so every context position gets a signed contribution to the actual prediction. Its analytically useful finding is a **split between two regimes** — predictions with a specific antecedent (coreference, agreement, copying) localise to few positions, while prior-driven predictions have diffuse contributions and are carried by the residual stream largely independently of any token. A large share of transformer behaviour is not token interaction at all.

The second turns this into automatic circuit extraction: view the forward pass as a graph, weight edges by contribution, and follow them backwards greedily above a threshold $\tau$. One forward pass, no contrastive template, so it scales to characterising models rather than single behaviours.

**The trade being made.** Attribution says a term is large; patching says removing it changes the output. These come apart, and the papers are explicit that they buy scale by giving up the counterfactual. That is precisely the axis on which an intervention-based method like the selector has an argument — but the argument has to be *made*, not assumed.

### [Analyzing Source and Target Contributions](../pdfs/analyzing_source_target_contributions_predictions_neural.pdf) — Voita, Sennrich, Titov (ACL 2021)

Layerwise relevance propagation with **conservation**, so each prediction's source and target contributions sum to one and become directly comparable. Tracks how the balance shifts with training, data noise, and exposure-bias conditions.

**The transferable idea is the accounting constraint.** Rather than scoring tokens independently, relevance conservation partitions a fixed total, which is what makes across-condition comparison meaningful. Any measure hoping to compare interaction structure between two corpora — which is the domain-transfer question — needs a normalisation with this property, or the comparison is between differently-scaled quantities.

### [A Primer on the Inner Workings of Transformer-based LMs](../pdfs/primer_inner_workings_transformerbased_language_models.pdf) — Ferrando et al. (2024)

The map. Organises the field around the additivity of the residual stream, classifies methods by which decomposition they compute and whether they measure correlation or counterfactual effect, and shows several apparently distinct techniques compute the same quantity. Read it to place any proposal before writing related work.

---

## 3. What these structures get validated against

Nothing in §1–2 validates against downstream task performance. Every evaluation in this file is one of: agreement with gold syntax, faithfulness under ablation, or human plausibility. Two papers define the syntactic ground truth being used.

### [Structural Probe](../pdfs/structural_probe_finding_syntax_word_representations.pdf) and [Emergent linguistic structure](../pdfs/emergent_linguistic_structure_artificial_neural_networks.pdf) — Hewitt & Manning; Manning et al. (PNAS 2020)

The probe fits one global linear $B$ such that $\|B(h_i - h_j)\|_2^2 \approx d_{\text{tree}}(w_i, w_j)$ for *all* pairs simultaneously, so success implies the whole parse geometry is embedded, not that individual relations are decodable. The PNAS synthesis adds the attention-head evidence — individual heads tracking specific dependency relations well above positional baselines.

**Their role here.** They are what Perturbed Masking was designed to replace: same target structure, but requiring supervision and a fitted transformation. They also supply the caveat the whole file inherits — probe success shows structure is *recoverable*, which is strictly weaker than showing the model *uses* it.

### [What Does BERT Look At?](../pdfs/what_does_bert_look_analysis_berts.pdf) — Clark et al.

The descriptive baseline for attention-head specialisation, and the origin of the "no-op attention to `[SEP]`" observation that Kobayashi later explained mechanically.

---

## 4. Summary

| Method | Route | Object produced | Label-free? | Cost | Validated against |
|---|---|---|---|---|---|
| [Perturbed Masking](../pdfs/perturbed_masking_parameterfree_probing_analyzing_interpreting.pdf) | intervention | $T\times T$ impact matrix | **yes** | $O(T^2)$ passes | gold parses |
| [Phrase-aware baselines](../pdfs/pretrained_language_models_aware_phrases_simple.pdf) | observation | adjacency distances → tree | **yes** | $O(1)$ pass | gold parses |
| [Vector norms](../pdfs/attention_weight_analyzing_transformers_vector_norms.pdf) | decomposition | weighted per-head contributions | **yes** | $O(1)$ pass | word alignment |
| [Residual + LN](../pdfs/incorporating_residual_normalization_layers_analysis_masked.pdf) | decomposition | full sublayer contributions | **yes** | $O(1)$ pass | descriptive |
| [ALTI](../pdfs/measuring_mixing_contextual_information_transformer.pdf) | decomposition | layer-wise contribution matrices | **yes** | $O(1)$ pass | faithfulness |
| [ALTI-Logit](../pdfs/explaining_transformers_use_context_build_predictions.pdf) | decomposition | signed contribution to predicted logit | **yes** | $O(1)$ pass | faithfulness |
| [Flow Routes](../pdfs/information_flow_routes_automatically_interpreting_language.pdf) | decomposition | sparse computation subgraph | **yes** | $O(1)$ pass | known circuits |
| [Attention flow](../pdfs/quantifying_attention_flow_transformers.pdf) | decomposition | rolled-out attention | **yes** | $O(1)$ pass | descriptive |
| [Source/target relevance](../pdfs/analyzing_source_target_contributions_predictions_neural.pdf) | decomposition | conserved 2-way split | **yes** | $O(1)$ pass | training dynamics |
| [Structural probe](../pdfs/structural_probe_finding_syntax_word_representations.pdf) | fitted probe | tree distances | **no** | fit required | gold parses |

---

## 5. Novelty assessment

**Not novel: measuring label-free token dependency from a frozen encoder.** Perturbed Masking did it by intervention in 2020; the ALTI line does it by decomposition, more cheaply. Any framing along the lines of "nobody measures how tokens depend on each other without labels" is wrong and will be caught.

**Still open, in descending order of how defensible each looks.**

*Downstream validation.* Not one paper here correlates its interaction structure with task performance. Every evaluation is syntax agreement, faithfulness, or human plausibility. This is the same gap as in the label-free geometry files, and it is the one with the clearest path: take an impact matrix, derive a statistic, correlate against per-token or per-class F1.

*Aggregation.* All of these are per-sentence, per-input objects. There is no corpus-level or word-type-level statistic of interaction structure — no RankMe for dependency matrices. That is a genuine hole and it is what the amortisation argument needs.

*Order above two.* Everything here is pairwise. The interaction-order results in the companion file argue intermediate-order structure is exactly where models fail, and a pairwise matrix is blind to it. The selector's bipartition is set-valued, not pairwise, which is a real type difference — but it must be argued as one, since a reviewer will ask why the pairwise matrix is not sufficient.

*Conditioning.* All of these run on raw representations. Rogue dimensions and sticky tokens apply to every distance computed in this file. Redoing any of them on whitened representations is cheap and may change conclusions — that is a contribution in itself, and a modest one.

**Three things to resolve before committing.**

First, decide **intervention versus decomposition**, and defend it. Decomposition is $O(1)$ against the selector's $O(T)$ or worse, and it avoids off-distribution inputs entirely. The counter-argument is that it measures correlation rather than counterfactual effect — but that argument has to be made explicitly and, ideally, demonstrated on a case where the two disagree.

Second, note that [ALTI-Logit's regime split](../pdfs/explaining_transformers_use_context_build_predictions.pdf) is a threat to the framing. If a large share of predictions are prior-driven and carried by the residual stream rather than by context, then token interaction is not where the action is for those predictions, and the measure will be uninformative exactly where the model is already confident.

Third, and most seriously, the **order-sensitivity results** in the companion file — shuffled pretraining costing almost nothing, 75–90% of GLUE predictions surviving word shuffling, NLI models accepting permuted premises — collectively suggest that inter-token structure may account for much less of model behaviour than the interpretability literature's attention to it implies. That is the single strongest objection to this entire direction and it needs a positive answer, not a footnote. Sequence labelling may be the right venue precisely because it is more order-dependent than sentence classification, but that has to be shown.
