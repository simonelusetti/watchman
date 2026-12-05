# Read OBS, weak submodularity, identifiability, then DRO

A PhD student working on structure-aware second-order pruning should read four connected bodies of work. Each one either supports or corrects a specific claim in the project. **Strand 1** runs from Optimal Brain Surgeon through K-FAC to The LLM Surgeon and a 2025–2026 group of bias- and affine-folding papers. Those papers mean the project cannot claim novelty for "fold removed constants into downstream biases" on its own. What survives from abstracts alone is crediting cleanup-freed parameters $K(D)$ *inside* the selection objective, under a global K-FAC Fisher, solved combinatorially. **Strand 2** supports lifting $K$ to a coverage function, which is textbook. It also produces the most important correction: compensated Fisher damage, viewed as a function of the deletion set $D$, is **weakly supermodular, not weakly submodular**. The constrained problem "min damage s.t. $K \ge k$" therefore falls into a problem class that no paper the notes found has analysed. **Strand 3** supplies the theory for treating cleanup moves as exactly singular rather than merely sloppy: Sussmann, Fukumizu, Amari, and MBAM from the sloppiness literature. It also supplies a direct empirical counterpoint, Matveev et al. 2026. **Strand 4** shows that the spread coefficient is exactly the χ²-DRO identity of Duchi and Namkoong and the leading empirical-Bernstein term. It is not a risk bound for a mask chosen on the same data. It also ties "compensation as a dial" to the generalisation–stability trade-off of Bartoldson et al. For a first pass, read Hassibi–Stork, Martens–Grosse, The LLM Surgeon, CBS, DVBP+OB²C and Ballini et al., Serra 2021, El Halabi et al., Das–Kempe and Elenberg et al., Iyer–Bilmes 2013, Qian et al., Fukumizu and Sussmann, Kunstner et al., Namkoong–Duchi and Maurer–Pontil, Heskes 1998, and Bartoldson et al. All four sets of notes checked every identifier, apart from the exceptions flagged in the table. Almost none of the papers was read in full.

Evidence markers used below follow the notes' own labels. *[full]* means the claim was checked against the paper's text or PDF. *[abs]* means it comes from the fetched abstract. *[rec]* means the researchers recalled it and did not check it this session. *[inf]* means it is the researchers' own derivation or inference. Unless a paper is marked *[full]*, it was not read in full. Every novelty gap below comes from abstracts and a small number of targeted searches.

## Thirty years of OBS lead to The LLM Surgeon and 2026 bias folding

Read the lineage in order. **OBD** chooses weights to delete using second derivatives, a diagonal Hessian *[abs]* ([NeurIPS 1989](https://papers.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html)). **OBS** uses the full set of second-order derivatives to remove a connection and update the remaining weights *[abs]* ([NeurIPS 1992](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html)). This is the project's deletion-plus-compensation quadratic. In its standard multi-weight form (recalled, not re-derived in the notes) it reads

$$d(D) \;=\; \tfrac12\, w_D^\top \big[(F^{-1})_{DD}\big]^{-1} w_D .$$

Next read **L-OBS**, which bounds total degradation by per-layer reconstruction errors *[abs]* ([arXiv](https://arxiv.org/abs/1705.07565)). Then **WoodFisher**, the main Fisher-OBS comparator, which inverts the empirical Fisher through the Woodbury identity *[abs]* ([arXiv](https://arxiv.org/abs/2004.14340)). Its critique of K-FAC is *[rec]*. After that, read the **Combinatorial Brain Surgeon**. It selects weights to remove jointly because deleted weights can cancel one another *[abs]* ([arXiv](https://arxiv.org/abs/2203.04466)), which makes it the direct precedent for the MIQP over small pools. **OBC** makes layer-wise OBS exact using rank-one inverse updates *[abs]* ([arXiv](https://arxiv.org/abs/2208.11580)). **SparseGPT**, the project baseline, scales the same idea to models with more than 175B parameters at 60% unstructured sparsity *[abs]* ([arXiv](https://arxiv.org/abs/2301.00774)). The combinatorial descendants come next. **OSSCAR** prunes neurons and heads by local search with low-rank updates up to OPT-30B *[abs]* ([arXiv](https://arxiv.org/abs/2403.12983)). It is the closest structured analogue of the neuron prox plus greedy cover. **iCBS** re-solves small CBS subproblems block by block *[abs]* ([arXiv](https://arxiv.org/abs/2411.17796)), so it is the nearest relative of MIQP-over-pools. ALPS (whose CG refinement parallels CG compensation), FALCON (FLOP-denominated budgets, relevant to how $K(D)$ is counted), ZipLM, SlimGPT and SOSP are supporting reads. SOSP is the one to check if the worry is that block-diagonal K-FAC misses coupling across layers *[abs]* ([arXiv](https://arxiv.org/abs/2110.11395)).

For curvature, read **K-FAC**, which approximates each layer's Fisher block as a Kronecker product of two small matrices *[abs]* ([arXiv](https://arxiv.org/abs/1503.05671)). Then **EigenDamage**, structured pruning in the Kronecker eigenbasis *[abs]* ([arXiv](https://arxiv.org/abs/1905.05934)). Then the most important comparator, **The LLM Surgeon** (ICLR 2024). It scales K-FAC to LLMs, chooses rows and columns to remove with correlated compensation, and prunes 20–30% of OPT and Llama-2-7B *[abs]* ([arXiv](https://arxiv.org/abs/2312.17244)). The notes point out that it is missing from the project's baseline list, and they recommend adding it *[inf]*. Eschenhagen et al. explain how to compute K-FAC factors correctly when weights are shared along the sequence dimension of transformers *[abs]* ([arXiv](https://arxiv.org/abs/2311.00636)). That matters for computing OPT-125M factors.

The novelty-critical reads come last. Several papers already compensate removed units by folding into biases or other weights. **FLAP** adds bias terms after removing columns *[abs]* ([arXiv](https://arxiv.org/abs/2312.11983)). **Neuron Merging** folds a pruned neuron into the next layer *[abs]* ([arXiv](https://arxiv.org/abs/2010.13160)). **Variance-Based Pruning** folds the mean activations of low-variance neurons back into the model *[abs]* ([arXiv](https://arxiv.org/abs/2507.12988)). **CORP** generalises constant folding to affine folding using closed-form ridge regression *[abs]* ([arXiv](https://arxiv.org/abs/2602.05243)). The two closest are recent. **DVBP + OB²C** (ECCV 2026) adds mean-shift compensation to the OBC objective. It proves that this reduces the layer-wise Hessian to the activation covariance and derives a closed-form update *[abs]* ([arXiv](https://arxiv.org/abs/2608.17657)). **Ballini et al. 2026** compensate each removal with an optimal perturbation of the adjacent bias, in fully connected nets, which is the same setting as the project's MNIST MLPs *[abs]* ([arXiv](https://arxiv.org/abs/2602.20467)). On the exact-cleanup side, Serra et al. remove ReLUs that are provably stable using MILP, losslessly *[abs]* ([arXiv](https://arxiv.org/abs/2001.00218)). They then scale the method to exact compression of up to 56% of connections *[abs]* ([arXiv](https://arxiv.org/abs/2102.07804)). Kwon et al. 2022 is the closest earlier post-training framework that searches a Fisher mask and then compensates by least squares *[abs]* ([arXiv](https://arxiv.org/abs/2204.09656)). DepGraph formalises which coupled parameters have to be removed together *[abs]* ([arXiv](https://arxiv.org/abs/2301.12900)).

**Correction for the project.** The notes conclude *[inf]* that novelty cannot rest on bias or constant folding. Three things are possibly distinctive. The first is crediting $K(D)$ inside the selection objective. The second is doing so under a global K-FAC Fisher rather than a layer-wise activation covariance. The third is solving the problem combinatorially. These rest on abstracts only. DVBP+OB²C and Ballini et al. need to be read in full to rule out the first point. The notes also conjecture *[inf]* that DVBP's covariance result is the layer-wise counterpart of folding a constant under K-FAC with a centred A-factor. The notes found no 2025–2026 survey of second-order pruning. The 2024 v2 of Cheng et al. is the newest general survey they verified *[abs]* ([arXiv](https://arxiv.org/abs/2308.06767)).

## Compensated damage is weakly supermodular in the deletion set

Start with the classics. **Nemhauser–Wolsey–Fisher 1978** gives the (1 − 1/e) greedy guarantee *[rec]* ([Crossref](https://api.crossref.org/works/10.1007/BF01588971)). **Wolsey 1982** analyses greedy for minimum modular cost subject to a submodular cover constraint, with a log-factor guarantee *[rec]* ([Crossref](https://api.crossref.org/works/10.1007/BF02579435)). **Feige 1998** shows these factors cannot be improved *[rec]* ([Crossref](https://api.crossref.org/works/10.1145/285055.285059)). Lifting $K$ to a coverage function is therefore textbook. The notes add one condition that has to be stated *[inf]*: a coordinate covered by several candidates must be counted once. An example is a weight that lies in neuron $j$'s fan-in cut and also in neuron $i$'s fan-out cut. Counting it once is what makes $K$ a coverage function rather than a sum. **Minoux's lazy greedy** relies on stale upper bounds that are valid only under submodularity *[rec]* ([Crossref](https://api.crossref.org/works/10.1007/BFb0006528)). Lazy re-scoring is therefore exact for the coverage part only. Once the score mixes in damage, it becomes a heuristic *[inf]*.

Next read **Das–Kempe**, who introduce the submodularity ratio $\gamma$ and bound it by sparse eigenvalues for R²-type objectives *[rec]* ([arXiv](https://arxiv.org/abs/1102.3975)). Then **Elenberg et al.**, who extend this to any loss satisfying restricted strong convexity and smoothness *[rec]* ([arXiv](https://arxiv.org/abs/1612.00804)). Then **El Halabi, Srinivas & Lacoste-Julien** (NeurIPS 2022), the central prior work. They frame choosing the neurons to keep in one layer, with re-optimised next-layer weights, as weakly submodular maximisation solved greedily *[abs]* ([arXiv](https://arxiv.org/abs/2203.04940)). That framing is per-layer and survivor-side. It has no structural-savings term and no cascade across layers.

**The direction of the project's claim needs to flip.** The notes' derivation *[inf]* writes damage as a constant minus the best reduction $R$ achievable by re-optimising on the survivors:

$$d(D) = c - R(V\setminus D),\qquad d(D\cup\{e\}) - d(D) = R(V\setminus D) - R\big(V\setminus (D\cup\{e\})\big).$$

The marginal damage equals $e$'s marginal value relative to a survivor set, and that survivor set shrinks as $D$ grows. If $R$ is (weakly) submodular, the marginal therefore *grows*, which makes $d$ (weakly) **supermodular** in $D$. Elenberg's constant is stated for sparse $S$. In pruning the survivor set is dense, so the relevant quantity is the conditioning of the inverse-Fisher block on small $D$ *[inf]*. The right vocabulary is the supermodularity ratio and generalised curvature of **Bian et al.**, whose greedy guarantee is (1/α)(1 − exp(−αγ)) *[rec]* ([arXiv](https://arxiv.org/abs/1703.02100)). Another option is **Sakaue's** two-sided weak modularity. Its abstract states that no polynomial-time algorithm can improve on greedy's guarantees *[abs]* ([arXiv](https://arxiv.org/abs/1805.11251)). Curvature-based results from Sviridenko–Vondrák–Ward *[abs]* ([arXiv](https://arxiv.org/abs/1311.4728)) also apply.

**This changes the constrained form.** The problem "min $d(D)$ s.t. $K(D)\ge k$" minimises a weakly supermodular cost subject to a submodular cover. That is *not* Iyer–Bilmes' setting, where the cost is submodular *[abs]* ([arXiv](https://arxiv.org/abs/1311.2106)). In survivor variables it becomes a weakly submodular maximisation subject to a lower bound on a decreasing submodular function. The notes found no paper covering either form *[inf]*. Three templates come closest. Iyer–Bilmes 2013 has a submodular cost. **Wang et al. 2023** minimise linear or submodular cost under a *non-submodular* cover constraint, with a precedence-constrained variant that might model cascades *[abs]* ([Crossref](https://api.crossref.org/works/10.1142%2FS0217595923400122)). Crawford et al. 2019 handle an approximate, non-submodular oracle *[abs]* ([ar5iv](https://ar5iv.arxiv.org/html/1908.00653)). The knapsack form "max $K$ s.t. damage ≤ $\rho$" is closer to existing results. **Qian et al. (IJCAI 2017)** maximise a monotone $f$ under a monotone non-submodular cost with a generalised cost-benefit greedy *[abs]* ([IJCAI](https://www.ijcai.org/proceedings/2017/0364.pdf)). They achieve

$$\frac{\alpha_f}{2}\big(1-e^{-\alpha_f}\big)$$

against an optimum whose budget is adjusted. With lifted $K$ ($\alpha_f$ equal to one) this gives ½(1 − 1/e). The Fisher conditioning would enter through the cost's submodularity ratio in the budget adjustment *[inf]*, and that ratio may be poor because damage is supermodular in $D$. This route has not been checked against Qian's full theorem.

**The argument against the penalised form needs restating.** Iyer–Bilmes 2012 prove multiplicative inapproximability for minimising a *difference of submodular functions* *[abs]* ([arXiv](https://arxiv.org/abs/1207.0560)). But damage − λK has the structure "supermodular-ish minus submodular". The hardness argument has to be checked for that exact structure and cannot be cited by analogy *[inf]*. **Harshaw et al.** give a positive result (distorted greedy) when the penalty is modular *[rec]* ([arXiv](https://arxiv.org/abs/1904.09354)). It does not apply directly because $K$ is a coverage function, but it should be cited next to Iyer–Bilmes.

**Claim (1), that $K$ is non-submodular in weight space, has no prior statement in the literature the notes found.** Feldman–Izsak's supermodular degree, which generalises Fisher–Nemhauser–Wolsey to arbitrary monotone functions *[abs]* ([arXiv](https://arxiv.org/abs/1407.6328)), is the natural measure of how far $K$ is from submodular. Obozinski–Bach give convex relaxations for non-submodular combinatorial penalties *[rec]* ([arXiv](https://arxiv.org/abs/1205.1240)). Cascades across three or more layers add supermodular interactions to the coverage part *[inf]*: once the other inputs of a downstream neuron $m$ are gone, removing its last input frees $m$ entirely. That puts the problem in Bai–Bilmes' submodular+supermodular regime *[rec]* ([arXiv](https://arxiv.org/abs/1801.07413)). One alternative is to use "closure" candidates, each defined as a neuron together with everything that dies with it. This restores coverage relative to a fixed baseline mask. The closures form a laminar family, which matches hierarchical group norms *[rec]* ([arXiv](https://arxiv.org/abs/1009.2139)). For exact solutions instead of greedy, read the group-L0 MIP work of Hazimeh–Mazumder–Radchenko *[rec]* ([arXiv](https://arxiv.org/abs/2104.07084)), then Bertsimas–Van Parys and Hazimeh–Mazumder–Saab. Read Bach 2010 for the convex envelope that a submodular support penalty induces *[rec]* ([arXiv](https://arxiv.org/abs/1008.4220)). The notes found no guarantee for **backward (deletion) greedy** on R²-type objectives. Couvreur & Bresler 2000 is the recalled reference, but its DOI could not be verified.

## Exact non-identifiability, not sloppiness, justifies function-preserving cleanup

The sloppiness literature explains why Fisher spectra span many decades. Read **Transtrum–Machta–Sethna 2011** for model-manifold geometry and boundaries ([arXiv](https://arxiv.org/abs/1010.1449)). Then **Transtrum & Qiu 2014 (MBAM)**: move along the least-sensitive geodesic until reaching a manifold boundary, then take the limit (method description *[rec]*). MBAM has no arXiv version and must be obtained by DOI ([BYU record](https://physics.byu.edu/docs/publication/2569)). The arXiv ID 1405.5524 that circulates for it actually belongs to a cosmology paper ([arXiv](https://arxiv.org/abs/1405.5524)). Transtrum's 2016 "gray-box" follow-up is an open-access companion ([arXiv](https://arxiv.org/abs/1605.08705)). Machta et al. 2013 cover parameter-space compression ([arXiv](https://arxiv.org/abs/1303.6738)). The Quinn et al. 2023 review covers the field and was cited by the supervisor ([arXiv](https://arxiv.org/abs/2111.07176)). Mattingly et al. show that priors which maximise information from finite data favour simpler models by ignoring directions the data cannot constrain *[abs]* ([arXiv](https://arxiv.org/abs/1705.01166)). The notes infer that this justifies accepting boundary moves when data are finite. They also infer that MBAM's boundary limits (saturation, zeroing, merging) are the direct ancestor of the project's exact cleanup moves *[inf]*.

The neural identifiability classics were not named in the brief. In the notes' judgement they are the most directly relevant theory. **Sussmann 1992** shows that weights are identifiable up to permutations and sign flips ([Crossref](https://api.crossref.org/works?query.bibliographic=Sussmann+Uniqueness+of+the+weights+for+minimal+feedforward+nets+with+a+given+input-output+map&rows=2)). **Fukumizu 1996** shows that the MLP Fisher is nonsingular if and only if the network is minimal ([Crossref](https://api.crossref.org/works/10.1016%2F0893-6080%2895%2900119-0)). **Amari–Park–Ozeki 2006** characterise the singular subsets of neuromanifolds, namely zero units and duplicated units ([Crossref](https://api.crossref.org/works/10.1162/neco.2006.18.5.1007)). All three content statements are *[rec]*. The notes read them as a one-to-one match with zeroing, mean replacement and signed merging *[inf]*. Şimşek et al. show that neuron-duplication symmetries connect minima into manifolds *[abs]* ([arXiv](https://arxiv.org/abs/2105.12221)). Self & Liang give the mixture-of-χ² null for constraints on a boundary ([Crossref](https://api.crossref.org/works/10.1080/01621459.1987.10478472)), which is what calibrates a Wald-type Fisher distance *[inf]*. Raue et al. separate structural from practical non-identifiability ([Crossref](https://api.crossref.org/works/10.1093/bioinformatics/btp358)).

On Fisher pitfalls, **Kunstner et al.** explain why the model Fisher should be used instead of the empirical Fisher ([arXiv](https://arxiv.org/abs/1905.12558)). The project already does this. **Karakida et al.** show that wide-net Fisher spectra are mostly near zero with a few large outliers ([arXiv](https://arxiv.org/abs/1806.01316), [arXiv](https://arxiv.org/abs/1910.05992)). **Papyan** finds a three-level outlier hierarchy ([arXiv](https://arxiv.org/abs/1901.08244)). Together they predict the null shape that any spectral "gap test" faces *[inf]*. The test has to tell exact, symmetry-induced zeros apart from a near-zero bulk that is not exactly zero. Yang–Mao–Chaudhari argue *[full, body text]* that sloppy input correlations carry over to deep-net Fisher and Hessian spectra ([arXiv](https://arxiv.org/abs/2110.14163v3)). Mao et al. 2024 bring the Sethna–Transtrum toolkit to deep nets ([arXiv](https://arxiv.org/abs/2305.01604)).

Singular learning theory fills the gap that Fisher-based penalties leave *[inf + rec]*. When the Fisher is singular, the learning coefficient $\lambda$ replaces $d/2$, so exact redundancy changes complexity in a way that Fisher penalties cannot see. Read **Watanabe's WBIC** ([JMLR](https://jmlr.org/papers/v14/watanabe13a.html)) and his book. Then **Lau et al.**, who give a scalable local learning coefficient estimator ([arXiv](https://arxiv.org/abs/2308.12108)). Then **Urdshals et al. 2025**, who find that LLC estimates track compressibility closely, sometimes linearly, on Pythia under quantisation and factorisation *[abs]* ([arXiv](https://arxiv.org/abs/2510.12077)). Aoyagi–Watanabe give the exact learning coefficient for reduced-rank regression ([Crossref](https://api.crossref.org/works?query.bibliographic=Aoyagi+Watanabe+Stochastic+complexities+of+reduced+rank+regression+in+Bayesian+estimation&rows=2)), which is the singular-learning analogue of a rank cut *[rec]*. **The counterpoint to engage is Matveev et al. 2026.** They find that functional redundancy is spread across parameter directions rather than visible in individual weights or neurons *[abs]* ([arXiv](https://arxiv.org/abs/2608.30741)). That suggests unit-aligned exact moves capture only part of compressibility *[inf]*. Berman et al. 2026 (2609.16129) was left out of the strand because it has already been read.

## The β is a χ²-DRO identity, not a risk bound

The spread objective is mean KL + $\beta$·std KL with

$$\beta=\sqrt{\frac{2\log(1/\eta)}{n}}.$$

**Namkoong & Duchi 2017** prove *[full]* an exact identity for losses in a bounded range ([arXiv PDF](https://arxiv.org/pdf/1610.02581)):

$$\sup_{P:\,D_{\chi^2}(P\,\|\,\hat P_n)\le \rho/n}\mathbb{E}_P[\ell] \;=\; \mathbb{E}_{\hat P_n}[\ell] + \sqrt{\frac{2\rho\, s_n^2}{n}} .$$

The identity holds whenever no worst-case weight is clipped to zero, which happens with high probability for large $n$. Setting $\rho$ equal to $\log(1/\eta)$ reproduces the project's $\beta$ exactly. **Maurer & Pontil's** Theorem 4 *[full]* gives the fixed-hypothesis empirical-Bernstein bound for $Z_i$ in $[0,1]$ ([arXiv PDF](https://arxiv.org/pdf/0907.3740)):

$$\mathbb{E}Z-\frac1n\sum_i Z_i \le \sqrt{\frac{2V_n\ln(2/\delta)}{n}}+\frac{7\ln(2/\delta)}{3(n-1)} .$$

Their uniform bound and their learning guarantee for sample-variance penalisation instead use the constant 18 together with a covering-number log *[full]*. Defensible wording, following the notes *[inf]*: "$\beta$ has the form of the empirical-Bernstein confidence term for a fixed model, which is exactly the χ²-DRO risk at radius $\log(1/\eta)/n$." Indefensible wording: "the objective is a high-probability bound on the pruned model's risk." The mask is selected on the same data, so a bound would need a union bound over masks, adding roughly $k\log p$ to $\rho$. Both results also require bounded losses, and per-example KL is unbounded, so a bound would need clipping. The penalty form itself is unaffected. The notes also derive *[inf]* that the IRLS reweighting of the Fisher equals the DRO worst-case weights in the unclipped regime, and that clipping the weights at zero recovers the convex DRO version. They did not check whether $s_n^2$ is normalised by 1/n or 1/(n − 1). Duchi–Glynn–Namkoong give the general f-divergence expansion of the same idea *[abs]* ([arXiv](https://arxiv.org/abs/1610.03425)). **Gotoh–Kim–Lim** choose the robustness level from a bootstrap mean–variance frontier *[abs]* ([arXiv](https://arxiv.org/abs/1711.06565v1)), which is a principled alternative to fixing $\beta$ through $\eta$. Hooker et al. show that compression damage concentrates on a long tail of exemplars *[abs]* ([arXiv](https://arxiv.org/abs/1911.05248)). That is the empirical case for penalising spread, since the variance of per-example KL is large exactly when damage falls on a few examples *[inf]*.

The variance in the spread objective is variance *across examples for one fixed model*. Bias–variance is about variance *across training sets*, and the two must not be conflated *[inf]*. **Heskes 1998** *[full]* gives the exact log-loss decomposition ([CORE PDF](https://core.ac.uk/download/16185425.pdf)):

$$\mathbb{E}_D\,\mathrm{KL}(q\,\|\,\hat p_D)=\mathrm{KL}(q\,\|\,\bar p)+\mathbb{E}_D\,\mathrm{KL}(\bar p\,\|\,\hat p_D),\qquad \bar p(y)\propto\exp\,\mathbb{E}_D\log\hat p_D(y).$$

Here $\bar p$ is a normalised geometric mean, and the decomposition gives no finite-sample estimator. Heskes 2025 shows that only Bregman divergences admit such clean decompositions *[full, HTML]* ([arXiv](https://arxiv.org/html/2501.18581v4)). Measuring it requires an ensemble at each sparsity level. The notes' protocol *[inf]* crosses random seeds with data subsets, following Neal et al. ([arXiv](https://arxiv.org/abs/1810.08591)) and Adlam–Pennington ([arXiv](https://arxiv.org/abs/2011.03321)). Yang et al. find variance to be bell-shaped in width ([arXiv](https://arxiv.org/abs/2002.11328)), so variance along a pruning path need not be monotone *[inf]*. The notes also derive *[inf, flagged "needs checking"]* that optimal compensation provably lowers Laplace predictive variance, since

$$J_S F_{SS}^{-1} J_S^\top \preceq J F^{-1} J^\top$$

by the Schur complement, while the damage raises bias. The formal home for this Jacobian–inverse-Fisher quadratic form is Immer et al.'s GLM predictive ([arXiv](https://arxiv.org/abs/2008.08400)). This variance is parameter uncertainty, and it approximates variance across training sets only for a well-specified model.

**Compensation as a dial** has a direct counterpart in the literature. **Bartoldson et al.** find that pruning's generalisation benefit grows with *instability*, meaning the immediate drop in test accuracy, and behaves like noise injection *[abs]* ([arXiv](https://arxiv.org/abs/1906.03728)). Full compensation minimises exactly that instability *[inf]*. The project's evidence is new in one respect: it shows the dip *without retraining*, which these studies did not test. Jin et al. find that size reduction alone does not explain pruning's effect on generalisation *[abs]* ([arXiv](https://arxiv.org/abs/2210.13738v1)). He et al. find sparse double descent ([arXiv](https://arxiv.org/abs/2206.08684)). Both regularisation effects appear in models that overfit, which is consistent with the dip appearing on the overfit MLP and not on pretrained OPT-125M *[inf]*. On the robustness side of the dial, Arora et al. tie compressibility to noise stability *[abs]*; their specific cushion quantities are *[rec]* ([arXiv](https://arxiv.org/abs/1802.05296)). Novak et al. give a per-example Jacobian diagnostic ([arXiv](https://arxiv.org/abs/1802.08760)). Liebenwein et al. show that out-of-distribution and noise robustness degrade before test accuracy does ([arXiv](https://arxiv.org/abs/2103.03014)). The notes form a testable hypothesis, not a finding *[inf]*: compensation rescales the surviving weights and could raise per-layer noise gain.

## Where the notes found no prior work

Six gaps recur across the strands, all based on abstracts and limited search. First, no paper credits cleanup-freed parameters as savings inside a second-order selection objective. DVBP+OB²C and Ballini et al. still need full-text reads to confirm this. Second, no paper states that structural savings are non-submodular in weight space, or analyses cascades as breaking coverage. Third, no approximation guarantee was found for a weakly supermodular cost under a coverage constraint, nor for backward greedy under restricted conditioning. Fourth, no paper applies MBAM or a block-Fisher gap test separating exact from sloppy redundancy to neural pruning, from about four searches. No paper uses LLC or RLCT to decide which structural moves to accept. Fifth, no paper measures Heskes-style bias and variance along a pruning path. Sixth, no paper studies post-hoc, closed-form-compensated pruning as a mechanism for generalisation or shrinkage.

## Conclusion

The main correction concerns how the project is framed. "Damage is weakly submodular" is the wrong way round once damage is written in deletion variables, and fixing it moves the constrained problem out of the Iyer–Bilmes family into territory the notes found unanalysed. That is a risk, because existing guarantees cannot be cited directly. It is also an opportunity: the most natural theoretical contribution is a Qian-style knapsack guarantee, or a Wolsey-style cover guarantee, in which the Fisher's restricted conditioning on small deletion sets plays the role of the supermodularity ratio. Similarly, $\beta$ is best presented as a χ²-DRO radius, possibly tuned on held-out data à la Gotoh et al., rather than as a confidence level.

The identifiability literature supplies the conceptual separation the project needs between exactly singular directions (Sussmann–Fukumizu sets, which are free to remove) and sloppy directions (Karakida bulk, which cost damage). Matveev et al. are the strongest reason to quantify how much compressibility the exact moves actually capture. Full-text reads are still needed for every novelty gap, starting with DVBP+OB²C, Ballini et al. and Qian et al.

## Consolidated reading table

Tiers are the notes' own: core, supporting, background, and overflow (verified but lower priority). "Baseline" marks the project's comparison methods. Unless flagged, each identifier was checked against its arXiv abs page, Crossref record or proceedings page. Venues are not listed because most were not verified.

| Title | First author | Year | Identifier | Strand | Tier |
|---|---|---|---|---|---|
| Optimal Brain Damage | LeCun | 1989 | NeurIPS proc. hash 6c9882bbac1c7093bd25041881277658 | 1 | core |
| Second order derivatives for network pruning: Optimal Brain Surgeon | Hassibi | 1992 | NeurIPS proc. hash 303ed4c69846ab36c2904d3ba8573050 | 1 | core |
| Learning to Prune Deep Neural Networks via Layer-wise Optimal Brain Surgeon | Dong | 2017 | arXiv:1705.07565 | 1 | core |
| WoodFisher: Efficient Second-Order Approximation for Neural Network Compression | Singh | 2020 | arXiv:2004.14340 | 1 | core |
| The Combinatorial Brain Surgeon | Yu | 2022 | arXiv:2203.04466 | 1 | core |
| Optimal Brain Compression | Frantar | 2022 | arXiv:2208.11580 | 1 | core |
| SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot | Frantar | 2023 | arXiv:2301.00774 | 1 | core, baseline |
| OSSCAR: One-Shot Structured Pruning ... with Combinatorial Optimization | Meng | 2024 | arXiv:2403.12983 | 1 | core |
| Scalable iterative pruning of large language and vision models using block coordinate descent (iCBS) | Rosenberg | 2024 | arXiv:2411.17796 | 1 | core |
| Optimizing Neural Networks with Kronecker-factored Approximate Curvature | Martens | 2015 | arXiv:1503.05671 | 1, 3 | core |
| EigenDamage: Structured Pruning in the Kronecker-Factored Eigenbasis | Wang | 2019 | arXiv:1905.05934 | 1, 3 | core |
| The LLM Surgeon | van der Ouderaa | 2024 | arXiv:2312.17244 | 1 | core |
| A Fast Post-Training Pruning Framework for Transformers | Kwon | 2022 | arXiv:2204.09656 | 1 | core |
| Denoised Variance-Based Pruning with Optimal Brain Bias Compensation | Lee | 2026 | arXiv:2608.17657 | 1 | core |
| Elimination-compensation pruning for fully-connected neural networks | Ballini | 2026 | arXiv:2602.20467 | 1 | core |
| Variance-Based Pruning for Accelerating and Compressing Trained Networks | Berisha | 2025 | arXiv:2507.12988 | 1 | core |
| CORP: Closed-Form One-shot Representation-Preserving Structured Pruning for Transformers | Zhang | 2026 | arXiv:2602.05243 | 1 | core |
| Lossless Compression of Deep Neural Networks | Serra | 2020 | arXiv:2001.00218 | 1 | core |
| Scaling Up Exact Neural Network Compression by ReLU Stability | Serra | 2021 | arXiv:2102.07804 | 1 | core |
| ZipLM: Inference-Aware Structured Pruning of Language Models | Kurtic | 2023 | arXiv:2302.04089 | 1 | supporting |
| ALPS: Improved Optimization for Highly Sparse One-Shot Pruning for LLMs | Meng | 2024 | arXiv:2406.07831 | 1 | supporting |
| FALCON: FLOP-Aware Combinatorial Optimization for Neural Network Pruning | Meng | 2024 | arXiv:2403.07094 | 1 | supporting |
| Fast and Effective Weight Update for Pruned Large Language Models | Boža | 2024 | arXiv:2401.02938 | 1 | supporting |
| SlimGPT: Layer-wise Structured Pruning for Large Language Models | Ling | 2024 | arXiv:2412.18110 | 1 | supporting |
| SOSP: Efficiently Capturing Global Correlations by Second-Order Structured Pruning | Nonnenmacher | 2021 | arXiv:2110.11395 | 1 | supporting |
| Kronecker-Factored Approximate Curvature for Modern Neural Network Architectures | Eschenhagen | 2023 | arXiv:2311.00636 | 1 | supporting |
| DepGraph: Towards Any Structural Pruning | Fang | 2023 | arXiv:2301.12900 | 1 | supporting |
| Neuron Merging: Compensating for Pruned Neurons | Kim | 2020 | arXiv:2010.13160 | 1 | supporting |
| Fluctuation-based Adaptive Structured Pruning for LLMs (FLAP) | An | 2023 | arXiv:2312.11983 | 1 | supporting, baseline |
| SliceGPT: Compress Large Language Models by Deleting Rows and Columns | Ashkboos | 2024 | arXiv:2401.15024 | 1 | supporting, baseline |
| LLM-Pruner: On the Structural Pruning of Large Language Models | Ma | 2023 | arXiv:2305.11627 | 1 | supporting, baseline |
| A Simple and Effective Pruning Approach for LLMs (Wanda) | Sun | 2023 | arXiv:2306.11695 | 1 | supporting, baseline |
| What is the State of Neural Network Pruning? | Blalock | 2020 | arXiv:2003.03033 | 1 | background |
| Sparsity in Deep Learning: Pruning and growth ... | Hoefler | 2021 | arXiv:2102.00554 | 1 | background |
| A Survey on Deep Neural Network Pruning: Taxonomy, Comparison, Analysis, and Recommendations | Cheng | 2023 | arXiv:2308.06767 | 1 | background |
| Data-Efficient Structured Pruning via Submodular Optimization | El Halabi | 2022 | arXiv:2203.04940 | 2 | core |
| Restricted Strong Convexity Implies Weak Submodularity | Elenberg | 2018 | arXiv:1612.00804; DOI 10.1214/17-AOS1679 | 2 | core |
| Submodular meets Spectral | Das | 2011 | arXiv:1102.3975 | 2 | core |
| Algorithms for Approximate Minimization of the Difference Between Submodular Functions | Iyer | 2012 | arXiv:1207.0560 | 2 | core |
| Submodular Optimization with Submodular Cover and Submodular Knapsack Constraints | Iyer | 2013 | arXiv:1311.2106 | 2 | core |
| On Subset Selection with General Cost Constraints | Qian | 2017 | IJCAI 2017 paper 364 (DOI unverified) | 2 | core |
| An analysis of the greedy algorithm for the submodular set covering problem | Wolsey | 1982 | DOI 10.1007/BF02579435 | 2 | core |
| Minimization Problems with Non-Submodular Cover Constraint | Wang | 2023 | DOI 10.1142/S0217595923400122 | 2 | core |
| Guarantees for Greedy Maximization of Non-submodular Functions with Applications | Bian | 2017 | arXiv:1703.02100 | 2 | core |
| Submodular Maximization Beyond Non-negativity | Harshaw | 2019 | arXiv:1904.09354 | 2 | core |
| On Maximization of Weakly Modular Functions | Sakaue | 2018 | arXiv:1805.11251 | 2 | core |
| Grouped Variable Selection with Discrete Optimization | Hazimeh | 2023 | arXiv:2104.07084; DOI 10.1214/21-AOS2155 | 2 | core |
| An analysis of approximations for maximizing submodular set functions—I | Nemhauser | 1978 | DOI 10.1007/BF01588971 | 2 | core |
| Structured sparsity-inducing norms through submodular functions | Bach | 2010 | arXiv:1008.4220 | 2 | core |
| Greed is Still Good: Maximizing Monotone Submodular+Supermodular Functions | Bai | 2018 | arXiv:1801.07413 | 2 | supporting |
| Constrained Monotone Function Maximization and the Supermodular Degree | Feldman | 2014 | arXiv:1407.6328 | 2 | supporting |
| Optimal approximation for submodular and supermodular optimization with bounded curvature | Sviridenko | 2013 | arXiv:1311.4728 | 2 | supporting |
| Submodular Cost Submodular Cover with an Approximate Oracle | Crawford | 2019 | arXiv:1908.00653 (checked via ar5iv) | 2 | supporting |
| Scalable Greedy Feature Selection via Weak Submodularity | Khanna | 2017 | arXiv:1703.02723 | 2 | supporting |
| Algorithms for Optimizing the Ratio of Submodular Functions | Bai | 2016 | PMLR 48:2751–2759 | 2 | supporting |
| A threshold of ln n for approximating set cover | Feige | 1998 | DOI 10.1145/285055.285059 | 2 | supporting |
| Accelerated greedy algorithms for maximizing submodular set functions | Minoux | 1978 (year unverified) | DOI 10.1007/BFb0006528 | 2 | supporting |
| Lazier Than Lazy Greedy | Mirzasoleiman | 2015 | arXiv:1409.7938 | 2 | supporting |
| The budgeted maximum coverage problem | Khuller | 1999 | DOI 10.1016/S0020-0190(99)00031-9 | 2 | supporting |
| A note on maximizing a submodular set function subject to a knapsack constraint | Sviridenko | 2004 | DOI 10.1016/S0167-6377(03)00062-2 | 2 | supporting |
| Convex Relaxation for Combinatorial Penalties | Obozinski | 2012 | arXiv:1205.1240 | 2 | supporting |
| Proximal Methods for Hierarchical Sparse Coding | Jenatton | 2011 | arXiv:1009.2139 | 2 | supporting |
| Structured Variable Selection with Sparsity-Inducing Norms | Jenatton | 2011 | arXiv:0904.3523 | 2 | supporting |
| Learning with Structured Sparsity | Huang | 2011 | arXiv:0903.3002 | 2 | supporting |
| Sparse High-Dimensional Regression: Exact Scalable Algorithms and Phase Transitions | Bertsimas | 2020 | arXiv:1709.10029 | 2 | supporting |
| Sparse Regression at Scale: Branch-and-Bound rooted in First-Order Optimization | Hazimeh | 2022 | arXiv:2004.06152 | 2 | supporting |
| Good Subnetworks Provably Exist: Pruning via Greedy Forward Selection | Ye | 2020 | arXiv:2003.01794 | 2 | supporting |
| Cost-effective outbreak detection in networks | Leskovec | 2007 | DOI 10.1145/1281192.1281239 | 2 | supporting |
| Submodular Function Maximization | Krause | 2014 | DOI 10.1017/CBO9781139177801.004 | 2 | background |
| Learning with Submodular Functions: A Convex Optimization Perspective | Bach | 2013 | arXiv:1111.6453 | 2 | background |
| Learning Sparse Neural Networks through L0 Regularization | Louizos | 2018 | arXiv:1712.01312 | 2 | background |
| A submodular-supermodular procedure with applications to discriminative structure learning | Narasimhan | 2005 | arXiv:1207.1404 | 2 | background |
| A Tight Linear Time (1/2)-Approximation for Unconstrained Submodular Maximization | Buchbinder | 2015 | DOI 10.1137/130929205 | 2 | background |
| Submodular Functions and Optimization (2nd ed.) | Fujishige | 2005 | ISBN 9780444520869 | 2 | background |
| SequentialAttention++ for Block Sparsification | Yasuda | 2024 | arXiv:2402.17902 | 2 | background (optional) |
| Model Reduction by Manifold Boundaries | Transtrum | 2014 | DOI 10.1103/PhysRevLett.113.098701 (no arXiv) | 3 | core |
| Manifold boundaries give "gray-box" approximations of complex models | Transtrum | 2016 | arXiv:1605.08705 | 3 | core |
| The geometry of nonlinear least squares with applications to sloppy models and optimization | Transtrum | 2011 | arXiv:1010.1449 | 3 | core |
| Information geometry for multiparameter models: New perspectives on the origin of simplicity | Quinn | 2023 | arXiv:2111.07176 | 3 | core |
| Parameter Space Compression Underlies Emergent Theories and Predictive Models | Machta | 2013 | arXiv:1303.6738 | 3 | core |
| A Regularity Condition of the Information Matrix of a Multilayer Perceptron Network | Fukumizu | 1996 | DOI 10.1016/0893-6080(95)00119-0 | 3 | core |
| Uniqueness of the weights for minimal feedforward nets with a given input-output map | Sussmann | 1992 | DOI 10.1016/S0893-6080(05)80037-1 | 3 | core |
| Singularities Affect Dynamics of Learning in Neuromanifolds | Amari | 2006 | DOI 10.1162/neco.2006.18.5.1007 | 3 | core |
| A Widely Applicable Bayesian Information Criterion | Watanabe | 2013 | arXiv:1208.6338 | 3 | core |
| Algebraic Geometry and Statistical Learning Theory | Watanabe | 2009 | DOI 10.1017/CBO9780511800474 | 3 | core |
| The Local Learning Coefficient: A Singularity-Aware Complexity Measure | Lau | 2023 | arXiv:2308.12108 | 3 | core |
| Compressibility Measures Complexity: MDL Meets Singular Learning Theory | Urdshals | 2025 | arXiv:2510.12077 | 3 | core |
| Limitations of the Empirical Fisher Approximation for Natural Gradient Descent | Kunstner | 2019 | arXiv:1905.12558 | 3 | core |
| Universal Statistics of Fisher Information in Deep Neural Networks: Mean Field Approach | Karakida | 2019 | arXiv:1806.01316 | 3 | core |
| Pathological spectra of the Fisher information metric and its variants in deep neural networks | Karakida | 2019 | arXiv:1910.05992 | 3 | core |
| The Training Process of Many Deep Networks Explores the Same Low-Dimensional Manifold | Mao | 2024 | arXiv:2305.01604 | 3 | core |
| Does the Data Induce Capacity Control in Deep Learning? | Yang | 2022 | arXiv:2110.14163 | 3 | core |
| Asymptotic Properties of MLEs and Likelihood Ratio Tests under Nonstandard Conditions | Self | 1987 | DOI 10.1080/01621459.1987.10478472 | 3 | core |
| Structural and practical identifiability analysis ... exploiting the profile likelihood | Raue | 2009 | DOI 10.1093/bioinformatics/btp358 | 3 | supporting |
| Perspective: Sloppiness and emergent theories in physics, biology, and beyond | Transtrum | 2015 | arXiv:1501.07668 | 3 | supporting |
| Maximizing the information learned from finite data selects a simple model | Mattingly | 2018 | arXiv:1705.01166 | 3 | supporting |
| Bayesian Renormalization | Berman | 2023 | arXiv:2305.10491 | 3 | supporting |
| Deep Learning is Singular, and That's Good | Murfet | 2022 | arXiv:2010.11560 | 3 | supporting |
| Stochastic complexities of reduced rank regression in Bayesian estimation | Aoyagi | 2005 | DOI 10.1016/j.neunet.2005.03.014 | 3 | supporting |
| New insights and perspectives on the natural gradient method | Martens | 2020 | arXiv:1412.1193 | 3 | supporting |
| A Kronecker-factored approximate Fisher matrix for convolution layers | Grosse | 2016 | arXiv:1602.01407 | 3 | supporting |
| Measurements of Three-Level Hierarchical Structure in the Outliers in the Spectrum of Deepnet Hessians | Papyan | 2019 | arXiv:1901.08244 | 3 | supporting |
| Geometry of the Loss Landscape in Overparameterized Neural Networks: Symmetries and Invariances | Şimşek | 2021 | arXiv:2105.12221 | 3 | supporting |
| Rethinking Parameter Counting in Deep Models: Effective Dimensionality Revisited | Maddox | 2020 | arXiv:2003.02139 | 3 | supporting |
| Where is the Information in a Deep Neural Network? | Achille | 2019 | arXiv:1905.12213 | 3 | supporting |
| Functional Degeneracy in Neural Networks: Measurement and Pruning | Matveev | 2026 | arXiv:2608.30741 | 3 | supporting |
| Bayesian Compression for Deep Learning | Louizos | 2017 | arXiv:1705.08665 | 3 | background |
| On the Distribution of the Likelihood Ratio | Chernoff | 1954 | DOI 10.1214/aoms/1177728725 | 3 | background |
| Natural Gradient Works Efficiently in Learning | Amari | 1998 | DOI 10.1162/089976698300017746 | 3 | background |
| Universally Sloppy Parameter Sensitivities in Systems Biology | Gutenkunst | 2007 | arXiv:q-bio/0701039 | 3 | overflow |
| On the Dynamics of Inference and Learning | Berman | 2022 | arXiv:2204.12939 | 3 | overflow |
| An Analytical Characterization of Sloppiness in Neural Networks: Insights from Linear Models | Mao | 2025 | arXiv:2505.08915 | 3 | overflow |
| Emergence of Invariance and Disentanglement in Deep Representations | Achille | 2018 | arXiv:1706.01350 | 3 | overflow |
| Variational Dropout Sparsifies Deep Neural Networks | Molchanov | 2017 | arXiv:1701.05369 | 3 | overflow |
| Effective dimension of machine learning models | Abbas | 2021 | arXiv:2112.04807 | 3 | overflow |
| A Practical Bayesian Framework for Backpropagation Networks | MacKay | 1992 | DOI 10.1162/neco.1992.4.3.448 | 3 | overflow |
| Keeping the neural networks simple by minimizing the description length of the weights | Hinton | 1993 | DOI 10.1145/168304.168306 | 3 | overflow |
| Variational Dropout and the Local Reparameterization Trick | Kingma | 2015 | arXiv:1506.02557 | 3 | overflow |
| Double/debiased machine learning for treatment and structural parameters | Chernozhukov | 2018 | arXiv:1608.00060; DOI 10.1111/ectj.12097 | 3 | overflow |
| Model Boundary Approximation Method as a Unifying Framework for Balanced Truncation and Singular Perturbation Approximation | Paré | — | arXiv:1901.02569 (title matched on author listing only) | 3 | overflow |
| Empirical Bernstein Bounds and Sample Variance Penalization | Maurer | 2009 | arXiv:0907.3740 | 4 | core |
| Variance-based Regularization with Convex Objectives | Namkoong | 2017 | arXiv:1610.02581 | 4 | core |
| Statistics of Robust Optimization: A Generalized Empirical Likelihood Approach | Duchi | 2016 | arXiv:1610.03425 | 4 | core |
| Bias/Variance Decompositions for Likelihood-Based Estimators | Heskes | 1998 | DOI 10.1162/089976698300017232 | 4 | core |
| The Generalization-Stability Tradeoff In Neural Network Pruning | Bartoldson | 2020 | arXiv:1906.03728 | 4 | core |
| Pruning's Effect on Generalization Through the Lens of Training and Regularization | Jin | 2022 | arXiv:2210.13738 | 4 | core |
| Sparse Double Descent: Where Network Pruning Aggravates Overfitting | He | 2022 | arXiv:2206.08684 | 4 | core |
| Stronger generalization bounds for deep nets via a compression approach | Arora | 2018 | arXiv:1802.05296 | 4 | core |
| Improving predictions of Bayesian neural nets via local linearization | Immer | 2021 | arXiv:2008.08400 | 4 | core |
| Robustness to Pruning Predicts Generalization in Deep Neural Networks | Kuhn | 2021 | arXiv:2103.06002 | 4 | core |
| What Do Compressed Deep Neural Networks Forget? | Hooker | 2019 | arXiv:1911.05248 | 4 | core |
| Sensitivity and Generalization in Neural Networks: an Empirical Study | Novak | 2018 | arXiv:1802.08760 | 4 | core |
| Rethinking Bias-Variance Trade-off for Generalization of Neural Networks | Yang | 2020 | arXiv:2002.11328 | 4 | core |
| Learning Models with Uniform Performance via Distributionally Robust Optimization | Duchi | 2018 | arXiv:1810.08750 | 4 | supporting |
| Calibration of Distributionally Robust Empirical Optimization Models | Gotoh | 2017 | arXiv:1711.06565 | 4 | supporting |
| Exploration-exploitation tradeoff using variance estimates in multi-armed bandits | Audibert | 2009 | HAL hal-00711069 (DOI unverified) | 4 | supporting |
| A Modern Take on the Bias-Variance Tradeoff in Neural Networks | Neal | 2018 | arXiv:1810.08591 | 4 | supporting |
| Understanding Double Descent Requires a Fine-Grained Bias-Variance Decomposition | Adlam | 2020 | arXiv:2011.03321 | 4 | supporting |
| A Unified Theory of Diversity in Ensemble Learning | Wood | 2023 | arXiv:2301.03962 | 4 | supporting |
| Bias-variance decompositions: the exclusive privilege of Bregman divergences | Heskes | 2025 | arXiv:2501.18581 | 4 | supporting |
| Non-Vacuous Generalization Bounds at the ImageNet Scale: A PAC-Bayesian Compression Approach | Zhou | 2019 | arXiv:1804.05862 | 4 | supporting |
| Spectral Pruning: Compressing Deep Neural Networks via Spectral Analysis and its Generalization Error | Suzuki | 2020 | arXiv:1808.08558 | 4 | supporting |
| Compression based bound for non-compressed network | Suzuki | 2020 | arXiv:1909.11274 | 4 | supporting |
| On the importance of single directions for generalization | Morcos | 2018 | arXiv:1803.06959 | 4 | supporting |
| Laplace Redux -- Effortless Bayesian Deep Learning | Daxberger | 2021 | arXiv:2106.14806 | 4 | supporting |
| A Scalable Laplace Approximation for Neural Networks | Ritter | 2018 | OpenReview Skdvd2xAZ (no arXiv) | 4 | supporting |
| Characterising Bias in Compressed Models | Hooker | 2020 | arXiv:2010.03058 | 4 | supporting |
| Pruning has a disparate impact on model accuracy | Tran | 2022 | arXiv:2205.13574 | 4 | supporting |
| Lost in Pruning: The Effects of Pruning Neural Networks beyond Test Accuracy | Liebenwein | 2021 | arXiv:2103.03014 | 4 | supporting |
| Provable Benefits of Overparameterization in Model Compression | Chang | 2021 | arXiv:2012.08749 | 4 | supporting |
| Reconciling modern machine-learning practice and the classical bias–variance trade-off | Belkin | 2019 | arXiv:1812.11118 | 4 | background |
| A Unified Bias-Variance Decomposition and its Applications | Domingos | 2000 | ICML 2000 pp. 231–238 (no arXiv/DOI) | 4 | background |
| The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks | Frankle | 2019 | arXiv:1803.03635 | 4 | background |
