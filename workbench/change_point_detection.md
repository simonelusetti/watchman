---
slug: time_series/change_point_detection
papers: [bayesian_online_changepoint_detection, online_inference_multiple_changepoint_problems, optimal_detection_changepoints_linear_computational_cost, evaluation_change_point_detection_algorithms]
---

## Change Point Detection in Time Series

Change point detection (CPD) is the problem of locating times at which the generative process of a time series changes abruptly — a shift in mean, variance, or full distribution — partitioning the series into segments that are internally homogeneous. It matters wherever regimes exist: financial volatility shifts, sensor faults, genomic segmentation. The field splits along one fundamental axis: **offline** (retrospective) methods see the whole series and seek the best global segmentation, while **online** (sequential) methods must decide, as each observation arrives, whether a change has just occurred — the setting relevant to live trading, monitoring, and streaming data.

### The online Bayesian formulation

**The setup.** We observe data points $x_1, x_2, \dots$ one at a time. The assumption is that the sequence is divided into *segments*: within a segment, observations come from one fixed distribution (say, returns with a certain mean and volatility); at unknown times, a *changepoint* occurs and the distribution abruptly switches to a new one. We never observe where the changepoints are — we only see the data. The question at every time step $t$ is: *has a change just happened, given everything seen so far?*

**The latent state: run length.** Because changepoints are unobserved, [Adams & MacKay 2007](../../pdfs/bayesian_online_changepoint_detection.pdf) introduce a hidden (*latent*) variable that encodes what we'd like to know but can't see: the **run length** $r_t$, defined as the number of time steps elapsed since the most recent changepoint. If $r_t = 5$, the current segment started 5 steps ago; if $r_t = 0$, a changepoint occurred at time $t$ itself. Instead of asking "is this a changepoint?" (a yes/no decision, which is brittle), we maintain the full probability distribution $P(r_t \mid x_{1:t})$ over *all possible* run lengths — "given the data so far, 3% chance the segment just started, 90% chance it started 12 steps ago, ...". Maintaining a belief distribution over a hidden state and updating it each time a new observation arrives is called **Bayesian filtering** (the Kalman filter is the classic example; here the hidden state is discrete).

**The update rule.** The heart of the method is that this belief can be updated *exactly* and *recursively* — the new belief is computed from the old belief plus the single new data point, never by revisiting the whole history:

$$
\underbrace{P(r_t, x_{1:t})}_{\text{new belief}} = \sum_{r_{t-1}} \underbrace{P(r_t \mid r_{t-1})}_{\text{how run lengths evolve}}\; \underbrace{P(x_t \mid r_{t-1}, x_t^{(r)})}_{\text{how well the current segment predicts } x_t}\; \underbrace{P(r_{t-1}, x_{1:t-1})}_{\text{old belief}}.
$$

This is nothing more exotic than the law of total probability: to know how likely run length $r_t$ is, sum over every hypothesis about yesterday's run length $r_{t-1}$, weighting each by (a) how likely that hypothesis was yesterday, (b) how likely yesterday's run length turns into today's, and (c) how well that hypothesis explains the new observation $x_t$. Term by term:

- **Transition term $P(r_t \mid r_{t-1})$.** A run length can only do two things: *grow* by one ($r_t = r_{t-1} + 1$, no changepoint) or *reset* to zero ($r_t = 0$, changepoint). The probability of resetting is given by the **hazard function** $H(r)$ — the prior probability that a segment ends now, given it has survived $r$ steps. In the simplest case (segment lengths geometrically distributed, i.e. "each step, a change happens with fixed probability") the hazard is constant, $H = 1/\lambda$, where $\lambda$ is the expected segment length. This is a modelling knob: it encodes how often you *expect* regimes to change before seeing any data.
- **Predictive term $P(x_t \mid r_{t-1}, x_t^{(r)})$.** Here $x_t^{(r)}$ denotes just the observations in the current segment (the last $r_{t-1}$ points). Each run-length hypothesis implies a different answer to "which recent data points share the current regime", hence a different prediction for $x_t$. Concretely: if the hypothesis says the segment is 100 points long, we predict $x_t$ from a distribution fitted to those 100 points; if it says the segment just started, we predict from the prior alone. A hypothesis that predicts $x_t$ well gains probability mass; one that predicts it badly loses mass. This is where detection actually happens: when new data stops looking like the old regime, *every* long-run-length hypothesis explains it poorly, and mass flows to $r_t = 0$. A changepoint announces itself as the run-length posterior collapsing toward zero.
- **"Conjugate posterior predictive" (the constant-time trick).** For the predictive term to be cheap, the segment model is chosen from an exponential family with a *conjugate* prior — e.g. Gaussian data with a Normal-Inverse-Gamma prior on (mean, variance). Conjugacy means the distribution "fitted to the segment so far" is summarised by a handful of running numbers (**sufficient statistics**: count, sum, sum of squares...), updated in $O(1)$ per step, and the prediction $P(x_t \mid \cdot)$ has a closed form (a Student-$t$, in the Gaussian case). No refitting, no optimisation — just arithmetic on a few accumulators per hypothesis.

**Why this formula is good.** Four properties, each nontrivial for competing approaches:

1. **It is exact.** No approximation is made anywhere — the recursion *is* the true posterior, unlike threshold heuristics or approximate inference. You get calibrated probabilities, not an alarm bell.
2. **It is online with bounded work.** At step $t$ there are $t+1$ possible run lengths, so an update costs $O(t)$ — and in practice hypotheses with negligible mass are dropped, making it effectively constant per step. Nothing is ever recomputed from raw history.
3. **It defers the decision.** Hard detectors must commit ("change at $t=57$") and their errors compound. The filter carries all hypotheses forward simultaneously and lets evidence settle the question a few steps later — ambiguity today is resolved by data tomorrow, automatically.
4. **It predicts, not just detects.** The one-step-ahead forecast averages over regime uncertainty, $P(x_{t+1} \mid x_{1:t}) = \sum_{r_t} P(x_{t+1} \mid r_t, x_t^{(r)})\, P(r_t \mid x_{1:t})$ — a hedged mixture of "the regime continues" and "we just reset". For finance this is often the real payoff: a volatility forecast that automatically widens when a regime change is suspected.

**The companion paper.** [Fearnhead & Liu 2007](../../pdfs/online_inference_multiple_changepoint_problems.pdf) is the same filter written on $C_t$, the *position* of the last changepoint (equivalent, since $r_t = t - C_t$), with two additions: exact backward simulation from the *joint* posterior over all changepoints (not just the latest one), and **optimal resampling** — when the number of live hypotheses grows too large, keep the heavy ones exactly and subsample the rest in a way provably minimising the approximation error — cutting the naive $O(n^2)$ total cost to $O(n)$. Together these two papers define BOCPD, the default online method.

### The offline penalised-cost formulation

Offline, the canonical objective is a penalised segmentation cost $\sum_{i} \mathcal{C}(y_{(\tau_{i-1}+1):\tau_i}) + \beta m$ over changepoints $\tau_1 < \dots < \tau_m$. [Killick et al. 2012](../../pdfs/optimal_detection_changepoints_linear_computational_cost.pdf) (PELT) solve this exactly by dynamic programming with a pruning rule — candidates $t$ satisfying $F(t) + \mathcal{C}(y_{(t+1):s}) + K \ge F(s)$ can never again be optimal and are discarded — giving expected linear time when changepoints grow linearly with $n$. PELT is the standard exact offline baseline (the `changepoint` R package) and the natural comparison point for any online method: it answers "what would we have concluded with hindsight".

### Evaluation

[van den Burg & Williams 2020](../../pdfs/evaluation_change_point_detection_algorithms.pdf) supply the empirical discipline the field lacked: 37 real-world series, each annotated by five humans, with an F1 metric over annotations and a segmentation *covering* metric. Their comparison of 14 algorithms finds BOCPD and binary segmentation strongest overall, heavy sensitivity to hyperparameters (defaults often lose to trivial baselines), and no method dominating across series — so method choice should be driven by the data regime and validated against annotated or simulated changepoints.

### Summary table

| Paper | Year | Setting | Approach | Key property |
|---|---|---|---|---|
| [Adams & MacKay](../../pdfs/bayesian_online_changepoint_detection.pdf) | 2007 | Online | Run-length posterior filtering | Exact, modular (any conjugate model), $O(t)$/step |
| [Fearnhead & Liu](../../pdfs/online_inference_multiple_changepoint_problems.pdf) | 2007 | Online | Exact filtering + particle approximation | Joint posterior samples; optimal resampling → $O(n)$ |
| [Killick et al. (PELT)](../../pdfs/optimal_detection_changepoints_linear_computational_cost.pdf) | 2012 | Offline | Penalised cost + pruned DP | Exact minimum in expected linear time |
| [van den Burg & Williams](../../pdfs/evaluation_change_point_detection_algorithms.pdf) | 2020 | Benchmark | Human-annotated evaluation | Covering/F1 protocol; BOCPD & BinSeg strongest |

### Design axes

**Online vs. offline** — BOCPD-family methods commit sequentially with bounded per-step cost; PELT-style methods optimise globally with hindsight. **Bayesian vs. penalised-likelihood** — the Bayesian filter yields a full posterior (calibrated uncertainty, predictive distributions), while penalised cost yields a point segmentation controlled by a single penalty $\beta$. **Exact vs. approximate** — notably, both camps achieve exactness cheaply: pruning (PELT) and optimal resampling (Fearnhead & Liu) are the respective devices. **Detection vs. prediction** — BOCPD is unique in doubling as a forecaster, since prediction marginalises over the run length; this is often the argument for it in financial applications, where the object of interest is the predictive distribution under regime uncertainty.

Not yet in the bank but part of the canon: Page (1954), whose CUSUM statistic founded sequential detection; Saatçi et al. (2010), which replaces BOCPD's conjugate segment model with Gaussian processes; and the Aminikhanghahi & Cook (2017) survey.
