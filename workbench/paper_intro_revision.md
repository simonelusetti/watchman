---
slug: paper_intro_revision
papers: []
---

## Marrying Three Visions: How to Architect the Introduction

Advisory only — no edits were made to `main.tex`. The introduction reads as "all over the place" (the tutor's word) for a concrete, non-sloppy reason: this paper has three authors with three different ideas of what the paper *is*, and the current intro tries to be all three in sequence without a spine connecting them. The fix is not to pick a winner. It is to find the single frame under which all three are the same story told at rising levels of ambition — which is not only possible here, it is the paper's biggest untapped strength.

### The three crown jewels

- **Preference biases (you, §5.5 / §5.6).** Encoders systematically over- and under-select semantic classes, and *disagree* with each other about which — SBERT treats named entities as load-bearing, ignores human rationales, splits on chunk type. This is the paper's new *knowledge about the world*.
- **STS-B sufficiency (your supervisor, §5.1).** A small fraction of tokens recovers the encoder's full similarity behaviour (full Spearman at ρ≈0.4). This is *validation that the instrument is trustworthy*, and it doubles as a genuine surprise about representational redundancy.
- **Grounding (your tutor, §5.3).** Those preferences predict how well an encoder's token embedder performs on a downstream task (NER). This is the *consequence*: the measurement is actionable, not a curiosity.

Three people, three "meats." Left as three parallel pitches, they read as a paper that can't decide what it's about. Arranged correctly, they are three rungs of one ladder.

### The spine: one object, three questions

There is exactly one object in this paper — a **representation-preserving salience** over tokens, made measurable by the selector — and the three findings are three questions asked of that one object:

1. **Can we trust the measurement?** → STS-B sufficiency. If the tokens the selector keeps really do preserve the encoder's behaviour, the instrument is valid. (Supervisor's jewel = the foundation everything else stands on. And the fact that so *few* tokens suffice is the first surprise.)
2. **What does the measurement reveal?** → preference biases. Turned on labelled data, the validated instrument exposes systematic, encoder-specific preferences over semantic classes. (Your jewel = the scientific core, the new knowledge.)
3. **Does it matter beyond interpretation?** → grounding. Those preferences predict downstream task suitability, so the probe is a design tool. (Tutor's jewel = the payoff that makes it practical.)

Validate → discover → apply. Each collaborator's favourite is one indispensable rung: remove the validation and the biases aren't trustworthy; remove the biases and there is nothing to ground; remove the grounding and the biases are "just" interpretation. **None is demoted — they are load-bearing for each other.** That mutual dependence is the argument that turns three visions into one paper.

### Why "diffuse" is actually a strength to sell, not hide

Most analysis papers answer one of those three questions. This one answers all three about a single object: it *validates* a new measurement, *uses* it to discover something non-obvious, and *shows the discovery has consequences*. Framed as a ladder, breadth reads as completeness and ambition — a full arc from "here is a new lens" to "here is what it sees" to "here is why you should care." Say this explicitly somewhere in the intro: few probes are carried from validation through discovery to downstream consequence in one paper. The abundance of things to talk about is the selling point, provided the reader is handed the ladder first so the individual rungs don't feel scattered.

### A proposed introduction skeleton

Six paragraphs the current draft roughly already has, reordered and re-pointed so the spine is visible from sentence one. (Prose is yours to write; this is architecture.)

1. **Hook = the object + the surprise, not the field.** Open on the claim only this paper can make: a sentence encoder's representation is preserved by a small, *identifiable*, and encoder-*specific* subset of its tokens — and which tokens differ across encoders in ways that predict downstream behaviour. Kill the generic "Sentence representations are central to many NLP systems" opener; it commits to nothing.
2. **The gap + the object.** Existing token-importance methods (gradients, attention, attribution) measure a proxy tied to a task label and model internals, and never test the property that matters here: does *removing* a token change the *representation*? Name the object you introduce to test it directly — representation-preserving salience — in one clean sentence.
3. **The ladder, stated outright.** One paragraph that lays out the three questions as one program: *is the measurement valid, what does it reveal, does it matter.* This is the paragraph that marries the three visions; it is currently missing entirely, and it is the single highest-value addition.
4. **Rung one — validity + surprise.** The selector recovers full similarity behaviour from a fraction of tokens (supervisor's jewel), which both validates the instrument and reveals unexpected redundancy. Keep it to a few sentences; the depth lives in §5.1.
5. **Rung two — the discovery.** Validated, the probe exposes systematic, encoder-specific preferences over named entities, rationales, and syntactic chunks (your jewel). This is the scientific heart; give it the most weight of the three.
6. **Rung three — the consequence + contributions list.** Preferences predict downstream NER suitability (tutor's jewel), so the probe is a design diagnostic, not only an interpretability tool. Close with an explicit, formatted contributions list (see the style checklist) that restates the three rungs as three contributions.

### The one-sentence thesis that holds all three

Aim for a single sentence, landing by the end of paragraph one or two, that contains the whole ladder — e.g.: *"We introduce a label-free, architecture-agnostic probe of representation-preserving salience, show it faithfully recovers a sentence encoder's behaviour from a fraction of its tokens, use it to reveal that encoders hold systematic and mutually distinct preferences over semantic classes, and show these preferences predict the encoder's suitability as a token embedder for downstream tasks."* Every collaborator finds their jewel in that sentence, and no reviewer can call the paper unfocused after reading it.

### The abstract: the ladder in miniature

The abstract is the sloppy reviewer's primary — often only — data source, and it must carry the same three-rung marriage as the intro, compressed to a single paragraph. Treat it as the intro's thesis sentence expanded to five or six sentences, not as a separate summary written in a different key. The current abstract (four paragraphs, zero numbers, findings buried in the fourth block) fails all three collaborators at once: your supervisor's redundancy result is stated without its magnitude, your bias finding is one clause among many, and the tutor's grounding is a trailing afterthought.

**Four moves the abstract must make, in order:**

1. **Open on the object and the surprise, not the field.** First sentence names what the paper introduces (a label-free, architecture-agnostic probe of representation-preserving salience) and the hook (a small, identifiable, encoder-specific subset of tokens preserves the representation). Do *not* open with "Sentence encoders map an entire sentence to a single vector" — that is the abstract-level twin of the generic intro opener, and it wastes the highest-value sentence in the paper.
2. **Rung one, with a number.** State the sufficiency result *and its magnitude*: retained tokens recover full-sentence similarity behaviour at roughly 40% retention. The number is what makes the sloppy reviewer believe there is a real result; per the style checklist, an AAAI abstract should contain at least one. This is the supervisor's jewel, and the number is what elevates it from "we validated our method" to "we found sentences are surprisingly redundant."
3. **Rung two, as the scientific core.** One or two sentences on the discovery: encoders hold *systematic and mutually distinct* preferences over semantic classes — named entities strongly retained, human rationales near-ignored, syntactic chunks label-dependent — and these differ across SBERT, E5, and Pythia. Give this the most words; it is the paper's new knowledge (your jewel).
4. **Rung three, as the payoff.** Close on consequence: these representation-level preferences predict the encoder's suitability as a token embedder for a downstream task (NER), so the probe doubles as a design diagnostic, not only an interpretability tool. This is the tutor's jewel and it earns the last sentence — the note the reader leaves on.

**Structural fixes to the current abstract:**

- **Collapse four paragraphs into one.** AAAI abstracts are a single block (style checklist). The current four-paragraph structure itself signals "unfocused" before a word is read.
- **Lead with findings, not activities.** Replace "We introduce… / Applied to… it reveals…" scaffolding with declarative results. "Encoders retain named entities and ignore sentiment rationales" beats "applied to token-annotated datasets, it reveals systematic encoder preferences."
- **Cut the methods throat-clearing.** The sentences on "a token embedding stage and a pooling stage… often the same token encoders employed in downstream tasks" (lines 40) are setup that belongs in the intro; the abstract should spend its words on results.
- **Fix the fragments and typos flagged in the style checklist** — "an entire sentence or sentence" (dup), "helping researcher" (→ researchers), "Producing preference values that correlated to downstream task's perfromances." (fragment + "performances") — these are in the abstract, the worst possible place for a pedantic reviewer to meet them.
- **State novelty precisely, not maximally.** If the abstract keeps a novelty claim, make it "first to repurpose token selection for representation preservation rather than label reproduction," not "the first lightweight, label-free selector" (which the body contradicts by borrowing Lei et al.'s architecture).

**A drop-in model (structure, not final prose):** *"We introduce a lightweight, label-free, architecture-agnostic probe that identifies the tokens most responsible for preserving a sentence encoder's representation. [Rung 1] We show these tokens recover the encoder's full sentence-similarity behaviour from as little as ~40% of the input, revealing substantial token-level redundancy. [Rung 2] Turned on labelled corpora, the probe exposes systematic, encoder-specific preferences over semantic classes: named entities are strongly retained, human sentiment rationales are effectively ignored, and syntactic chunks show label-dependent patterns, with SBERT, E5, and Pythia disagreeing in structured ways. [Rung 3] These representation-level preferences predict an encoder's suitability as a token embedder for downstream NER, making the probe both an interpretability tool and a lightweight design diagnostic."* One paragraph, findings-first, one number, all three jewels, every collaborator satisfied.

### The two-reviewer check on the married intro

- **The sloppy reviewer** (abstract + first paragraph + first figure + conclusion) must leave with the three rungs and the thesis sentence. If your paragraph 1 and the contributions list contain all three, the earlier "this is a compression paper" misread becomes impossible — they physically cannot skim past the ladder.
- **The pedantic reviewer** (reads everything) must find the intro's promises matched by the body and not oversold. Two current mismatches to reconcile while rewriting: (a) "the first lightweight, label-free selector" (abstract) sits one page from "we borrow the generator–predictor architecture of Lei et al. 2016" — reword to the defensible novelty (first to repurpose this for *representation preservation* rather than label reproduction); (b) "direct, intervention-based question" (intro) versus the Limitations' own admission that the masking induces distribution shift and is "not an intervention-free measure" — soften the intro or strengthen the limitation so they agree. A pedantic reviewer who catches the intro overselling relative to your own limitations section discounts everything in between.

### What this reframe does and doesn't require

It requires reordering and one new paragraph (the ladder, #3 above) — no new experiments. The three sections already exist; they are simply presented as siblings instead of as a sequence. The line-level copy-editing (typos, tense, the mangled paragraph 6 of the current intro) still needs doing, but that is polish; the structural marriage is the substance, and it is what converts "confusing and non-biting" into "broad and complete."
