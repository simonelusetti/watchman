---
slug: ner/active_learning_entity_linking
papers:
  - zero_hero_humanintheloop_entity_linking_low
  - entity_disambiguation_tight_labeling_budget
  - activeea_active_learning_neural_entity_alignment
  - active_learning_entity_alignment
  - reveal_unknown_outofknowledgebase_mention_discovery_entity
  - nastylinker_nilaware_scalable_transformerbased_entity_linker
  - exploring_partial_knowledge_base_inference_biomedical
  - distant_learning_entity_linking_automatic_noise
  - bootleg_chasing_tail_selfsupervised_named_entity
  - knowledgerich_selfsupervision_biomedical_entity_linking
  - effective_fewshot_named_entity_linking_metalearning
  - scalable_zeroshot_entity_linking_dense_entity
---

# Active Learning for Entity Linking

**Topic:** What exists — and conspicuously does not exist — when active selection is applied to entity linking, and how the available literature maps onto an AL-for-DS-EL section parallel to the existing AL-for-NER and AL-for-RE treatments.

**Papers covered:** 12 in bank. Companion to ./active_learning.md (AL for NER and RE) and ./entity_linking_coreference.md.

---

## 1. The headline: this literature is thin, and that is the finding

AL-for-NER rests on a well-populated lineage — Culotta & McCallum, Settles & Craven, Shen et al. — and AL-for-RE has at least a small dedicated body (MIAL, subsequence selection for medical RE). Entity linking has no equivalent. Exactly **two** papers in this collection perform active selection on EL proper:

| Paper | Year | Selection unit | What is actually selected |
|---|---|---|---|
| [Klie et al.](../../pdfs/zero_hero_humanintheloop_entity_linking_low.pdf) | 2020 | mention, interactively | next candidate to show the annotator, re-ranked from accumulated feedback |
| [Primadhanty & Quattoni](../../pdfs/entity_disambiguation_tight_labeling_budget.pdf) | 2023 | unlabeled mention | which mentions to annotate, via feature diversity + low-rank correction in a bilinear model |

Neither targets *distantly supervised* EL. Klie et al. builds annotation from scratch in low-resource domains; Primadhanty & Quattoni assume a clean-but-tiny labeling budget over an unlabeled pool. Both are classical AL in the "pool is unlabeled" sense — precisely the assumption a DS setting violates.

**Writing implication:** do not pad this into a false parallel with the NER/RE subsections. State the sparsity as a positive result. The absence of AL work on DS-EL is itself the gap the framework fills, and it is a stronger opening than a thin literature review pretending to be thick.

---

## 2. Entity alignment as the nearest available analogue

Entity alignment (matching entities *across* two KGs) is the closest task where AL has been studied seriously, and both papers transfer conceptually.

### [ActiveEA](../../pdfs/activeea_active_learning_neural_entity_alignment.pdf) — Liu et al., EMNLP 2021

Two contributions map directly onto the framework's selection-engine design.

**Structure-aware uncertainty.** Plain uncertainty $f^u$ is diffused over the KG via a stochastic influence matrix $W$ using power iteration,

$$
f^{su}_t = \alpha W f^{su}_{t-1} + (1-\alpha)\frac{f^{u}}{|f^{u}|},
$$

so an entity scores highly when it is uncertain *and* when resolving it collapses uncertainty for its neighbours. This is the KG-side counterpart of the *neighborhood disagreement* signal already proposed for the RE selection engine — and it argues for an EL selection engine that scores a mention not only by the linker's confidence but by how much the KG neighbourhood of the candidate entity constrains, or is constrained by, other mentions in the same sentence.

**Bachelor recognizer.** A binary classifier predicts entities with *no counterpart at all*, so budget is not spent on them: annotators would otherwise search fruitlessly before giving up. Formally $f^b(e^1_i) = \mathbb{1}_{f^s(e^1_i) > \gamma}$ over max matching score $f^s(e^1_i) = \max(S_{i,:})$, $S = H_1 H_2^\top$ from two GCN encoders.

This is the single most transferable idea in the section. The DS-EL analogue of a bachelor is a mention whose true referent is **not in the KG** — the *Apple Bagel Inc.* case in §5. ActiveEA's argument is that identifying these *before* querying the oracle is itself budget-saving, which supports promoting NIL-prediction from an oracle outcome to a selection-engine signal.

### [Berrendorf et al.](../../pdfs/active_learning_entity_alignment.pdf) — ECIR 2021

Two things worth citing, one of them uncomfortable.

- **Query design matters more than acquisition function.** Asking "does this pair match?" needs $|E_L| \times |E_R|$ queries and hits a match with probability $|A|/|E|^2$; asking "find the counterpart of this node" needs $|E_L| + |E_R|$ queries at $|A|/|E|$. Directly relevant to designing the EL oracle interaction — a confirm/reject oracle over a proposed DS link is the cheap-but-weak first form; asking the oracle to *supply* the correct entity is the expensive-but-informative second form. This is exactly the safe/less-safe oracle distinction in §5, and Berrendorf gives it a quantitative footing.
- **Passive matches active.** Precomputable structural heuristics (degree, betweenness, graph coverage) perform comparably to model-in-the-loop AL. Cite this as an honest caveat: the claim that AL is the natural mechanism should be defended, not assumed. It also suggests a cheap baseline the framework should beat — e.g. selecting mentions by KG-degree of the DS-assigned entity.

---

## 3. The EL-specific difficulty: the correct answer may not be reachable

The NER subsection's difficulty is *missing entities encoded as negative supervision*; the RE subsection's is *sentence-level granularity within a bag*. The EL analogue is structurally different and stronger: **for NER and RE the oracle can in principle always repair the label, but for EL the correct answer may be unreachable** — either not proposed by candidate generation, or not present in the KB at all.

**Difficulty 1 — the candidate-generation ceiling.** Already evidenced in the bank: [Le & Titov](../../pdfs/distant_learning_entity_linking_automatic_noise.pdf) report oracle recall of 77 under unrestricted surface matching, falling to ~50 when the candidate set is capped at 100 entities. No amount of oracle verification at the disambiguation stage recovers an entity that candidate generation never proposed. Selection engines that score only the model's disambiguation confidence are blind to this entire error class — the model can be perfectly confident among a candidate set that does not contain the answer. See also [BLINK](../../pdfs/scalable_zeroshot_entity_linking_dense_entity.pdf) for the retrieval/re-ranking split where this ceiling is imposed.

**Difficulty 2 — out-of-KB mentions (NIL).** Three papers give this formal treatment:

| Paper | Contribution | Use in the section |
|---|---|---|
| [BLINKout](../../pdfs/reveal_unknown_outofknowledgebase_mention_discovery_entity.pdf) | NIL as an explicit `[NIL]` candidate inside the softmax, jointly trained with $L_{NIL}$, rather than a post-hoc threshold | Justifies treating "no valid link" as a first-class oracle verdict rather than a rejection rule |
| [NASTyLinker](../../pdfs/nastylinker_nilaware_scalable_transformerbased_entity_linker.pdf) | Drops $E = E_k$; NIL mentions get cluster ids $c \in C$ via inter-mention affinity | Suggests deleted-in-EL sentences are not waste — recurring NIL clusters are candidate KG additions |
| [Partial KB inference](../../pdfs/exploring_partial_knowledge_base_inference_biomedical.pdf) | All three EL paradigms collapse in *precision* when the inference KB shrinks | Strongest empirical evidence that EL models cannot self-identify unlinkable mentions — i.e. model confidence is not a usable proxy for supervision validity in EL |

The third is the most useful single citation for the framework's central claim. The general argument in §4 — that a systematic DS error may be reproduced by the trained model *with high confidence* — has a clean EL-specific instantiation here: models keep emitting confident links for mentions whose referent is outside the target KB. Confidence-based selection alone provably misses these.

**Difficulty 3 (optional) — tail entities.** [Bootleg](../../pdfs/bootleg_chasing_tail_selfsupervised_named_entity.pdf) reports >85 F1 overall but <28 F1 on tail entities. This is the EL counterpart of the long-tail relation argument in the RE section, and it licenses the same remedy: navigate the KG to under-supported entities and use a generative model to synthesise annotated sentences, validated back through the NER oracle.

---

## 4. What a DS-EL selection engine would need

Assembling the above into the four-signal format used for the NER engine:

1. **Candidate-set adequacy** — flag mentions where the DS-assigned entity was reached only by weak surface matching, or where the candidate set is small/low-coverage. Targets the Le & Titov ceiling, which no confidence signal detects.
2. **NIL likelihood** — an explicit out-of-KB score (BLINKout-style) rather than a confidence threshold. Both a *selection* signal and a budget saver, per ActiveEA's bachelor argument.
3. **KG-structural disagreement** — does the DS-assigned entity cohere with the KG neighbourhoods of other entities linked in the same sentence? ActiveEA's power-iteration diffusion is the mechanism; the *Apple Ban* / *Apple Inc.* example is the failure it catches.
4. **Entity support / tail exposure** — prioritise mentions whose assigned entity has thin support, per Bootleg.

Note that signals 1 and 2 have **no NER or RE analogue** — they exist because EL's label space is an external, incomplete KB rather than a closed tag set. That asymmetry is the cleanest justification for why the framework's selection engines must be task-tailored rather than shared, and it is worth stating explicitly in the phase description.

---

## 5. Oracle design for the EL phase

The framework's safe/less-safe oracle distinction has direct support:

- **Safe (confirm/eliminate).** Consistent with the §5 design where an EL-phase oracle deletes rather than corrects. Supported by the observation across [KRISS](../../pdfs/knowledgerich_selfsupervision_biomedical_entity_linking.pdf) and [MetaBLINK](../../pdfs/effective_fewshot_named_entity_linking_metalearning.pdf) that weak and clean supervision are complementary rather than interchangeable — small verified sets have outsized value, so a conservative oracle producing a smaller clean set is defensible.
- **Less-safe (correct).** Berrendorf's query-cost analysis quantifies why: supplying the correct entity is a search over the whole KB, not a binary judgement.
- **Interactive assistance.** [Klie et al.](../../pdfs/zero_hero_humanintheloop_entity_linking_low.pdf) is the practical precedent — adaptive candidate re-ranking from accumulated annotator feedback gave a 35% speed-up. If the EL oracle is ever asked to *correct* rather than only confirm, this is the mechanism that makes it affordable, and it closes a feedback loop the current framework diagram does not yet show.

---

## 6. Gaps still open

- No paper applies AL to *distantly supervised* EL. The two AL-for-EL papers both assume an unlabeled pool.
- No paper does sequential NER → EL → RE correction; the interdependence argument is unsupported by direct evidence and should be presented as a design rationale, not a cited result.
- NIL-aware EL and AL-for-EL are entirely disjoint literatures. Nobody uses a NIL score as an *acquisition* signal — that combination appears genuinely novel and is worth claiming explicitly.
