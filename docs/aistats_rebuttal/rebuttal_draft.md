# Rebuttal draft — Submission 382 (AISTATS 2027)

Markers: `{TODO: …}` means confirm or replace before posting. Numbers marked *(prelim.)* come from
local runs (MacBook, see `notes_ru.md`) and should ideally be re-run on the cluster with the paper's protocol.

---

## 1. General response (to the AC and all reviewers)

We thank the AC and the reviewers for careful and constructive reviews. Several concerns are correct, and during
the rebuttal we ran additional analyses to quantify them. We summarize the main points here and reply to each
review separately.

**1. Unlabeled graphs: Monte Carlo vs. deterministic truncated walk moments (AC; ob6p-Q2).** We agree. Without
edge labels the kernel factorizes as $k(G_1,G_2)=\sum_k\mu_k a_k(G_1)a_k(G_2)$ with $a_k(G)=v^\top P^k w$
(App. A.12). Exact explicit features $(\sqrt{\mu_k}\,a_k)_{k\le K}$ therefore cost $K$ sparse mat-vecs per graph,
$O(K|E|)$ with $K=O(\log(1/\varepsilon)/\log(1/\lambda))$. We benchmarked this baseline with the same $v,w$,
$\lambda=0.7$ and a tail below $10^{-10}$. Its Gram time is 0.05 / 0.09 / 0.17 s on MUTAG / PTC_MR / ENZYMES. MCRWK
needs 0.20 / 0.36 / 0.66 s with $m=10^2$ (≈5.5% mean relative error) and 15 / 29 / 50 s with $m=10^4$ (≈0.55%).
*(prelim.)* On these benchmarks MCRWK thus has no practical advantage in the unlabeled case. Its only asymptotic
advantage is that its per-graph cost $O(m\bar K)$ does not depend on $|E|$, which matters only for graphs far
larger than ours. In the revision we will (i) add this baseline to Sec. 4 and Figs. 4–5, (ii) state this
explicitly, and (iii) present the unlabeled estimator only as the base case of the labeled one.
The labeled case is where no compact deterministic factorization exists. The exact explicit feature map is
indexed by label sequences (Kriege et al., ICDM 2014; DMKD 2019; we thank the AI reviewer for these references).
On MUTAG the number of non-zero coordinates over the dataset grows ≈2.1× per unit of walk length: $6.1\cdot10^3$
at $k=10$ and $4.8\cdot10^5$ at $k=16$. At $\lambda=0.7$, a $10^{-3}$ truncation error needs $k\approx 20$. We will
add explicit maps as a baseline.

**2. Labeled graphs: the variance at $\lambda=0.7$ (AC; ob6p-Q3; rnmD-W2).** We agree, and we can now
characterize this variance exactly. For one sample of the labeled estimator,

$$\mathbb E[\hat k^2]=C\sum_{k\ge0}\mu_k\,(v_1\otimes v_2)^\top M_q^{\,k}\,(w_1^{2}\otimes w_2^{2}),\qquad
M_q=\sum_{l}\frac{(Z^{(l)}_1P^{(l)}_1)\otimes(Z^{(l)}_2P^{(l)}_2)}{q_l},\quad Z^{(l)}_s=\mathrm{diag}(P^{(l)}_s\mathbf 1).$$

The proof is one induction over the walk steps, as in App. A.4. The second moment is thus itself an RWK-type
quantity, computable with the same solvers. For the geometric kernel it is finite **iff** $\lambda\,\rho(M_q)<1$.
For the exponential kernel it equals $e^{\lambda}v^\top e^{\lambda M_q}w^2$ and is always finite. Row sums of
$M_q$ are at most $1/q_{\min}$, so our condition $\lambda<q_{\min}$ is the worst case of this one. We checked the
formula against simulation: it agrees within 1% at $\lambda=0.1$ ($3\cdot10^5$ samples).
We took 300 random MUTAG pairs at $\lambda=0.7$ with the uniform $v,w$ of Sec. 4.3. There
$\lambda\rho(M_q)\ge1$ for 265 pairs with uniform $q$, for all 300 with $q\propto p$, and for 156 with
$q\propto\sqrt p$. **So the reviewers are right: in our main labeled experiments the variance is infinite for
most pairs.** The estimator stays unbiased and consistent, but without a CLT-rate guarantee. This explains the
slower rate in App. A.7 and the outlier in App. A.10. The exact threshold is less restrictive than our bound: for
uniform $q$ on MUTAG, the median pair has $\lambda^\ast=1/\rho\approx0.36$, against $q_{\min}=0.25$.
In the revision we will add this result and report $\lambda\rho(M_q)$ for every labeled experiment. We will run
the main labeled experiments inside the finite-variance regime and with the exponential kernel, and keep
$\lambda=0.7$ only as an explicitly flagged stress test. The $\lambda$-sensitivity study requested by rnmD is
already in App. A.10 ($\lambda=0.1,\dots,0.9$; Figs. 13–15); we will move its summary to the main text.

**3. Predictive value (AC; ob6p-W2).** We agree, and we found two causes, both in our protocol rather than in
RWK itself: the walk matrix and the range of the SVM penalty $C$. We used the normalized $P=D^{-1}A$ with uniform $v,w$. This is exactly the combination that
Vishwanathan et al. (JMLR 2010, Sec. 2) warn against. Since $P\mathbf 1=\mathbf 1$, the unlabeled kernel is
constant in $k$; the same holds for degree vectors, because $\pi^\top P=\pi^\top$. This is the degeneracy of
App. A.2, and the AI reviewer's remark on degree vectors. With edge labels the kernel is not degenerate, but each
length-$k$ block of its feature map sums to $v^\top P^k w=v^\top w$. It therefore compares only the *proportions*
of label sequences along walks, not their counts, and loses size, branching and cycle information.

We reran the exact kernel with the unnormalized adjacency $A$. This is the classical RWK of Gärtner et al. (2003)
and Vishwanathan et al. (2010), with $\lambda=c/\rho_{\max}^2$, $\rho_{\max}=\max_G\rho(A_G)$, so that every pair
converges. We used the protocol of Table 4, with $c\in\{0.01,\dots,0.9\}$ chosen in the inner CV *(prelim., local
run)*. Our pipeline reproduces Table 3 for $P$ to three decimals (0.761 / 0.768 / 0.741 on MUTAG). MUTAG accuracy,
edge labels only:

| | uniform $v,w$ | degree | normal |
|---|---|---|---|
| $P$, $\lambda=0.7$ (paper) | 0.761 | 0.768 | 0.741 |
| $P$, $\lambda$ by inner CV | 0.780 | 0.796 | 0.747 |
| $A$, $c$ by inner CV | **0.862** | 0.835 | 0.803 |
| no labels, $P$ (any $\lambda$) | 0.665 | 0.665 | 0.665 |
| no labels, $A$, $c$ by inner CV | 0.835 | 0.844 | 0.835 |

For reference, on MUTAG WL reaches 0.869 (edge labels) and a linear kernel on edge-label histograms 0.803. The
majority class is 0.665. On PTC_MR no RWK variant, with $P$ or $A$, labeled or not, leaves the level of the constant predictor (0.547–0.563 against 0.558). WL with edge labels reaches only 0.581 there, so edge labels carry little signal on this dataset. On AIDS, $A$ changes little (0.865–0.879 against 0.850–0.871 for $P$, $\lambda$ by inner CV); the main issue there is the $C$ grid, below. Thus with $A$, exact RWK is close to WL on MUTAG, and
without labels it rises from the constant predictor to 0.84.

*The $C$ grid.* Each normalized kernel value is dominated by the structure-free length-0 term (62–82% on MUTAG),
so the normalized Gram matrix is close to $\mathbf 1\mathbf 1^\top$ plus a correction of order
$10^{-2}$–$10^{-3}$. An SVM with a bias ignores the constant part, so the small correction acts like a
proportionally smaller $C$, and our grid $C\le10^2$ underfits. With the grid extended to $C\le10^6$ and nothing
else changed, the exact kernel on MUTAG rises from 0.761 to 0.823 ($P$, $\lambda=0.7$; 0.837 with $\lambda$ by
inner CV) and to 0.869 ($A$, $c=0.7$). That is the level of WL, which the wider grid leaves unchanged (0.869).
On AIDS, with $C\le10^2$, RWK at $\lambda=0.7$ sits exactly at the majority class (0.800) for both $P$ and $A$,
although a linear kernel on edge-label histograms, which is the length-1 term alone, reaches 0.995.
With $C\le10^6$ it reaches 0.938 ($P$) and 0.932 ($A$) at $\lambda=0.7$, still below WL (0.984). On PTC_MR the wider grid does not help (0.548–0.560). We will use the wider grid for all
methods in the revision.

*MCRWK with $A$.* The estimator carries over: $A^{(l)}/\Delta_{\max}$ is row-substochastic, and
$k_A(\lambda)=k_{A/\Delta_{\max}}(\lambda\Delta_{\max}^2)$. Walks are still sampled along edges; each step is
weighted by the number of matching neighbours. The second-moment formula of point 2 holds with
$Z^{(l)}=\mathrm{diag}(A^{(l)}\mathbf 1)$. With lengths drawn from $\mu/C$, the variance is infinite at useful
$c$. Drawing them instead from $\pi_k=(1-\beta)\beta^k$, with weight $\mu_K/\pi_K$, makes the second moment
$\sum_k\mu_k^2\pi_k^{-1}(v_1\otimes v_2)^\top M_q^k(w_1^2\otimes w_2^2)$. This is finite iff
$\lambda^2\rho(M_q)<\beta<1$, a much weaker condition, since $\lambda^2$ is small for $A$. We computed it exactly
on 100 MUTAG pairs with $q\propto p$, $c=0.7$ and one $\beta=0.8$ for the whole dataset. The variance is finite for
every pair, with a median relative standard error of 1.6% at $m=10^4$ (90th percentile 1.9%). With lengths from
$\mu/C$, it is infinite for every pair. We implemented this variant; ten independent runs on 16 MUTAG graphs show
no sign of bias (all $|z|<2.5$).

*Downstream accuracy of MCRWK* *(prelim., MUTAG, protocol of Table 4)*. At $m=10^4$, MCRWK with $A$ reaches 0.766
at $c=0.5$, against 0.727 for MCRWK in the paper's setting and 0.779 for the exact kernel at the same $c$. At
$c=0.7$–$0.9$, where the exact kernel is strongest (0.81–0.86), MCRWK stays at 0.73–0.75. The gap is not bias
but sensitivity of the SVM to small errors. The normalized Gram matrix is close to rank one (median entry 0.98,
62–82% of each kernel value comes from the length-0 term), and its eigenvalues beyond the fourth are below
$10^{-3}\lambda_1$. A relative error of 1%, which is what $m=10^4$ gives, has a spectral norm of
$1.5\cdot10^{-3}\lambda_1$ and masks exactly these directions. Adding only 0.1% i.i.d. noise to the *exact* kernel
already costs 2.5–5 points, for $P$ and $A$ alike. The wider $C$ grid does not help MCRWK (0.759 at $c=0.5$),
because a larger $C$ also amplifies the noise. With $A$, the error falls as $1/\sqrt m$, and at $m=10^5$ (one
run per setting) MCRWK reaches 0.803 at $c=0.5$ and 0.798 at $c=0.7$, matching the exact kernel (0.779 and 0.807),
with relative errors of 0.26% and 0.53%. In the paper's setting the error stays at 1.2% at $m=10^5$, as expected
from the infinite variance, and the accuracy at 0.713. On small molecules the gap between MCRWK and the exact
kernel is therefore larger than Table 4 suggests at $m=10^4$, and the revision will say so. We will report accuracy as a function of
$m$, and we will no longer present the mean relative error as evidence of downstream quality.

*Vertex labels* can be added with no algorithmic change, as composite arc labels $(\ell(x),\text{bond},\ell(y))$.
With $P$ on MUTAG *(prelim., 10-fold CV × 3 seeds)*, the exact kernel reaches 0.761 / 0.777 / 0.807 at
$\lambda$ = 0.1 / 0.3 / 0.7. MCRWK with $m=10^4$ reaches 0.730 at $\lambda=0.1$ and 0.706 at $\lambda=0.7$,
consistent with point 2.
*Baseline settings* are detailed in our reply to ob6p. In our GVoys implementation, anchors only decide where the
two half-walks are joined, an $O(1)$ lookup per step. Reducing them barely changes the runtime (−16% at $r=0.01N$) and increases
the error. Loosening the CG/FPI tolerance from $10^{-10}$ to $10^{-2}$ speeds them up only 3.2–3.3×, because each
iteration still costs $\Theta(|E_1|N_2+N_1|E_2|)$. Accuracy-matched CG is nevertheless faster than MCRWK up to
$N\approx10^3$; we will state this crossover.

**4. Positioning: WL, GNNs, non-geometric weights (AC; rnmD-W4; Yads).** We do not claim that RWK is more
accurate than WL, and a new run makes the gap concrete *(prelim.)*. Under the protocol of Table 4, the WL subtree
kernel reaches 0.83–0.87 on MUTAG, 0.58–0.63 on PTC_MR, 0.98–0.99 on AIDS and an RMSE of 0.77–1.70 on ZINC, the
range being over label variants. Exact RWK reaches 0.761 / 0.547 / 0.800 / 1.518. WL is ahead even when it uses
only the edge labels our RWK uses, and each WL Gram matrix takes under 8 s (table in the reply to rnmD). With
the two fixes of point 3 ($A$ and a wider $C$ grid), exact RWK matches WL on MUTAG (0.869 vs. 0.869), but not on
PTC_MR or AIDS (0.94 against 0.98). We will add these rows to Table 4 and state plainly that, on these
benchmarks, RWK is at best on par with WL in accuracy. Where the information lies in weights or geometry, it
is ahead: on Cuneiform 0.930 vs. 0.885 on the same graph, on Letter and Fingerprint by 3–9 points through a
continuous vertex kernel (reply to rnmD, W3 (iv)); MCRWK with random Fourier vertex features reaches the exact
kernel's accuracy there 23–24× faster (reply to Yads, Q1 (e)). Our contribution is an estimator for the RWK family, whose
walk statistics are also building blocks of modern models. Examples are random-walk positional encodings,
random-walk GNN layers that compare input graphs with learnable hidden graphs through RWKs (Nikolentzos &
Vazirgiannis, NeurIPS 2020), and graph random features.
*Weights:* MCRWK applies to any $\mu_k\ge0$ with $\sum_k\mu_k<\infty$, and is efficient when
$\sum_k k\mu_k<\infty$. This covers the exponential kernel (in our code), the $p$-step kernels recommended by
Sugiyama & Borgwardt (2015), power laws with exponent $>2$, and signed weights via $K\propto|\mu_k|$. GVoys, in
contrast, needs a modulation $f$ with $f*f=\mu$. We ran the exponential kernel already (reply to Yads, Q1) and
will add it to Table 4.

We will also fix every issue listed in the AI review; see the separate reply.

---

## 2. Response to Reviewer ob6p

We thank the reviewer for the precise questions. They led to the new analyses summarized in the general response.

**W1 / Q1 — baseline settings.** We ran both requested sweeps on labeled Barabási–Albert pairs: $\lambda=0.7$,
3 edge labels, normal $v,w$ as in Fig. 1, single thread, mean over 5 pairs per size. The reference is CG at
$10^{-10}$. *(prelim., local machine; absolute times differ from the cluster used in the paper)*

| N | method | time (s) | rel. error |
|---|---|---|---|
| 1024 | CG, tol 1e-10 (reference) | 0.39 | — |
| 1024 | CG, tol 1e-2 / 1e-4 / 1e-6 | 0.12 / 0.16 / 0.23 | 1.1e-3 / 3.6e-6 / 6.0e-9 |
| 1024 | GVoys, anchors N / 0.25N / 0.05N / 0.01N | 3.00 / 2.63 / 2.51 / 2.50 | 10.4% / 12.0% / 10.9% / 28.3% |
| 1024 | MCRWK, m = 1e2 / 1e3 / 1e4 | 0.025 / 0.048 / 0.24 | 9.0% / 3.5% / 1.4% |
| 4096 | CG, tol 1e-10 (reference) | 10.5 | — |
| 4096 | CG, tol 1e-2 / 1e-4 / 1e-6 | 3.15 / 4.68 / 6.31 | 1.1e-3 / 4.5e-6 / 7.0e-9 |
| 4096 | FPI, tol 1e-2 / 1e-4 | 3.19 / 5.12 | 4.3e-3 / 8.4e-5 |
| 4096 | GVoys, anchors N / 0.25N / 0.05N / 0.01N | 11.9 / 10.7 / 10.1 / 10.0 | 10.1% / 10.5% / 9.2% / 16.8% |
| 4096 | MCRWK, m = 1e2 / 1e3 / 1e4 | 0.086 / 0.10 / 0.31 | 6.9% / 2.8% / 1.7% |

*GVoys.* In our implementation, as in the reference code, each outer sample starts one walk from every vertex on
each side. Anchors only decide where the two sides are joined, an $O(1)$ lookup per step. The cost is therefore
$O(\text{samples}\cdot N\cdot\mathbb E[\text{len}])$ for any anchor count, linear in $N$ even with $r=N$. Fewer
anchors save at most 16% of the time and add a Horvitz–Thompson factor $N/r$ to the variance. The error stays at
about 10% down to $r=0.05N$ and rises to 17–28% at $r=0.01N$. Using all vertices is thus the favourable setting
for GVoys, not an unfavourable one. At $N=4096$, MCRWK with $m=10^3$ is over 100× faster than GVoys with any
anchor count and has a 3–4× lower error. We will state this in App. A.3 and correct Table 1: the GVoys entry
$O(mrN+p_{\rm halt}^{-1}m\log(r)N)$ describes the reference implementation, which stores an $m\times r\times N$
tensor of node-level features before contracting it with $v,w$. Our implementation, used in all experiments,
accumulates the two $r$-vectors directly, with a hash lookup per step, i.e. $O(m(N/p_{\rm halt}+r))=O(mN\,\mathbb E[\text{len}])$.
We thus compared against a faster GVoys than the reference code.

*CG/FPI.* Loosening the tolerance from $10^{-10}$ to $10^{-2}$ reduces the iteration count only logarithmically.
Each iteration still costs $\Theta(|E_1|N_2+N_1|E_2|)$, because the iterate is a dense $N_1\times N_2$ matrix.
The speed-up is 3.2–3.3×, against a 460× gap to MCRWK at $N=8192$ in Fig. 1. From $N=1024$ to $4096$ the CG
time grows ≈27× at tolerance $10^{-2}$, while MCRWK's grows 1.3×. We agree, however, that accuracy-matched CG is
competitive at moderate sizes. At $N=1024$, CG with tolerance $10^{-2}$ (0.12 s, 0.1% error) is both faster and
more accurate than MCRWK with $m=10^4$ (0.24 s, 1.4%). At $N=4096$, MCRWK with $m=10^4$ is 10× faster than CG
at $10^{-2}$ but less accurate (1.7% vs. 0.1%). We will add these accuracy-matched curves to Fig. 1 and state the
crossover explicitly. App. A.5 already notes that CG is faster for
$N\lesssim2^9$–$2^{11}$.

**W2 — practical evidence.** We agree. ZINC shows the expected trade-off of a randomized estimator: at $m=10^4$
MCRWK recovers 85% of the exact kernel's RMSE improvement over the constant predictor, in 1/119 of the time. We
agree that the kernel itself must be predictive for this to matter. We found that its weakness comes from our
normalized walk matrix $P=D^{-1}A$, which with uniform $v,w$ only compares label-sequence proportions (general
response, point 3). With the unnormalized $A$, the classical RWK, exact RWK on MUTAG with edge labels only rises
from 0.761 to 0.862, close to WL (0.869). On PTC_MR neither variant beats the constant predictor. A second protocol issue was our grid $C\le10^2$: with $C\le10^6$ the exact kernel of the paper rises to 0.823 on MUTAG and from the majority class (0.800) to 0.938 on AIDS (point 3).
MCRWK applies to $A$. With geometrically sampled walk lengths its variance is finite at $c=0.7$ for all tested
MUTAG pairs, and its SVM accuracy at $m=10^4$ rises from 0.727 to 0.766. It remains below the exact kernel at
larger $c$, because the normalized Gram matrix is nearly rank one and 1% errors mask its informative directions
(point 3). At $m=10^5$ MCRWK with $A$ matches the exact kernel (0.80), while the paper's setting does not converge
(0.713, relative error still 1.2%). We will report accuracy against $m$ and position MCRWK where exact computation is expensive: many
graphs, large graphs, dense or weighted graphs.

**Q2 — deterministic truncated features.** You are right. In the unlabeled case they are exact and 4–300× faster
than MCRWK on our datasets (general response, point 1). We will add them as a baseline and restrict our claims
accordingly. In the labeled case the analogous explicit map is indexed by label sequences, and its size grows
geometrically with the walk length.

**Q3 — reliable error estimates at the main settings.** At $\lambda=0.7$ with uniform $q$: **no**. The exact
second moment we derived (general response, point 2) shows that the variance is infinite for 88% of MUTAG pairs
in that setting. Neither our bound nor an empirical standard error is reliable there. In the finite-variance
regime, $\lambda\rho(M_q)<1$, which can be checked per pair, the answer is yes. (i) The closed-form variance gives
the error of any pair at the cost of one RWK solve on that pair, which can be used to calibrate $m$ on a few
pairs. (ii) The empirical variance of the $m$ i.i.d. terms gives valid CLT error bars. For the exponential kernel
the variance is always finite. We will report this diagnostic with every labeled experiment.
(iii) The finite-variance regime can be made to include the main settings. If walk lengths are drawn from
$\pi_k=(1-\beta)\beta^k$ with weight $\mu_K/\pi_K$, the condition becomes $\lambda^2\rho(M_q)<\beta<1$. For
the paper's $P$ at $\lambda=0.7$ ($q\propto p$, $\beta=0.9$), the variance becomes finite for 97% of 100 MUTAG
pairs, with a median relative standard error of 2.6% at $m=10^4$. For the unnormalized $A$ at $c=0.7$
($\beta=0.8$) it is finite for all of them, with a median of 1.6% (exact computation, no simulation).

---

## 3. Response to Reviewer rnmD

We thank the reviewer. We first clarify a point that we believe is a misunderstanding, then address the valid
concerns.

**W2 — is $\lambda=0.7$ admissible?** Yes. The restrictive bound $\lambda<1/\rho(A_\times)$ (e.g.
$\lambda<1/\Delta_\times$) arises for the *unnormalized* product adjacency $A_1\otimes A_2$. That is the setting
of Gärtner et al. (2003), Vishwanathan et al. (2010) and Sugiyama & Borgwardt (2015). We use the row-stochastic
$P=D^{-1}A$ (Sec. 3), so $\rho(P_1\otimes P_2)=\rho(P_1)\rho(P_2)=1$. In the labeled case,
$\|\sum_l P^{(l)}_1\otimes P^{(l)}_2\|_\infty=\max_{x,y}\sum_l Z^{(l)}_1(x)Z^{(l)}_2(y)\le1$. Hence the geometric
series converges for **every** $\lambda\in[0,1)$. We will state this explicitly in Sec. 3.
Sugiyama & Borgwardt show that the convergence bound for unnormalized $A_\times$ puts all the weight on length-1
walks ("halting"). This does not occur in that form here, since length-$k$ walks have weight $\lambda^k$ with
$\lambda$ up to 0.9. A related phenomenon does exist for normalized $P$: $P^kw$ converges to stationarity, so long
walks add little information (App. A.12). We will discuss this and cite [1].
Your question also led us to the main weakness of our setting. Normalization makes $\lambda=0.7$ admissible, but
at a price: with uniform $v,w$ the normalized kernel compares only label-sequence proportions (general response,
point 3). The unnormalized $A$ with $\lambda=c/\rho_{\max}^2$, $\rho_{\max}=\max_G\rho(A_G)$, respects the bound
for every pair by construction. With $c$ near 1, which [1] recommends against halting, it is much more
predictive: 0.862 against 0.761 on MUTAG. In the revision we will use it as the main setting.
*Sensitivity analysis:* it is in App. A.10 (Figs. 13–15). It covers $\lambda=0.1,\dots,0.9$ on synthetic graphs
and four TU datasets, labeled and unlabeled, and reports runtime, approximation error and SVC accuracy. We will
move a summary to the main text.
Your concern does point to a real issue in the **labeled** case, which we now quantify exactly. The variance of
the *estimator* (not the kernel) is finite iff $\lambda\rho(M_q)<1$. At $\lambda=0.7$ this fails for most MUTAG
pairs (general response, point 2). We will move the main labeled experiments into the finite-variance regime.

**W1 — practical significance.** We partly agree and will narrow our claims.
(a) In the unlabeled case a deterministic baseline, truncated walk moments, is exact and faster. MCRWK has no
practical advantage there (general response, point 1).
(b) Against GVoys, MCRWK is not merely a different point on the same trade-off curve. At equal runtime its error
is 2.8–41× lower with labels and 13–360× lower without (Sec. 4.1, App. A.5). The new anchor sweep shows that this
is not an artifact of the anchor setting (reply to ob6p).
(c) Against exact solvers, MCRWK wins for large graphs (Fig. 1) and for large datasets of labeled graphs: 35× to
over 1000× on AIDS (Fig. 2). Accuracy-matched CG is competitive for moderate graph sizes; see the reply to ob6p.

**W3 — datasets.** We currently use six TU datasets (MUTAG, PTC_MR, AIDS, ENZYMES, NCI1, ZINC) and synthetic
BA/ER/WS/SBM graphs with size and density sweeps. We agree that more variety helps, and we will choose the new
datasets where exact RWK computation is expensive. We ran three of them already *(prelim., stratified subsamples
of 1,000 / 1,000 / 400 graphs, protocol of Table 4 with $C\le10^4$; full-dataset WL in brackets)*:
(i) NCI1 (4,110 graphs; labeled here for the first time, with vertex labels as composite arc labels) and
Mutagenicity (4,337 graphs). Exact RWK reaches 0.71 on NCI1 and 0.70 on Mutagenicity with bond labels, 0.77 with
(atom, bond, atom) labels, against WL 0.78 / 0.77 (0.850 / 0.835).
(ii) D&D (1,178 graphs, 284 vertices on average): exact RWK 0.70, WL 0.79 (0.793). Graph size alone gives 0.78
here, so D&D says little about structure-based kernels.
Nikolentzos et al. (JAIR 2021, Table 5) report that the exact RW kernel of GraKeL times out on NCI1 (>24 h on one
thread) and runs out of memory on D&D (>64 GB). Computed per pair on the labeled product graph by Gauss–Lanczos
quadrature, without forming the product graph, the full exact Gram matrices take 4–9 CPU-hours (NCI1,
Mutagenicity) and 8–17 CPU-hours (D&D) on one core of a laptop, for all values of $c$ at once. We will add this
exact method as a baseline. On AIDS it needs $1.6$–$3.2\cdot10^3$ CPU-s for $P$ (all six values of $c$), about as
much as Direct for one $\lambda$ in Fig. 2 ($2.5\cdot10^3$ s, on different hardware), so the speed-up of MCRWK there
($73$ s at $m=10^4$) is unchanged. **MCRWK does not reach the exact kernel's accuracy on these datasets:** at $m=10^4$ it
gives 0.58 on NCI1, 0.63–0.65 on Mutagenicity and the majority class on D&D, and $m=10^5$ does not close the gap on
NCI1. With many arc labels (58–1,088 here), shared label sequences rarely match, and the remaining error masks the
small informative part of the nearly rank-one Gram matrix (point 3). We will report this as a limitation and
restrict the claims on labeled data to few-label settings;
(iii) BZR_MD, COX2_MD, DHFR_MD and ER_MD, complete graphs whose edges carry interatomic distances. We ran them
already *(prelim., exact kernels, protocol of Table 4 with $C\le10^6$)*. On the complete graph RWK with
distance weights beats WL on all four (0.71–0.81 against 0.63–0.74), since WL loses 7–11 points when the bond
graph is replaced by the complete graph, even with discretized distances. On the bond graph alone, however, WL
remains better on three of the four (e.g. 0.833 against 0.806 on ER_MD). We will report both, as an example of
dense weighted graphs. MCRWK does not reproduce the exact kernel on them: with 40–100 composite arc labels it
stays 6–13 points below it at $m=10^5$, and on graphs of 20–30 vertices it is not faster than our pairwise Lanczos
solver (60–480 s against 50–320 s per Gram matrix). We will state this as a limitation;
(iv) datasets where the information is in weights or geometry *(prelim., exact kernels, protocol of Table 4,
three seeds)*. On Cuneiform (267 graphs, 30 classes, 3-D point sets with vertex labels), on the same $k$-NN graph
with the same labels, RWK reaches 0.930 against 0.885 for WL, ahead on every seed. On Letter-low / -med / -high and
Fingerprint (2-D vertex coordinates), RWK with a Gaussian vertex kernel on the coordinates reaches 0.997 / 0.943 /
0.875 / 0.727 against 0.966 / 0.883 / 0.781 / 0.674 for WL with discretized coordinates; with the same
discretization RWK is on par (0.960 / 0.869 / 0.768 / 0.673), so the gain comes from the continuous vertex kernel.
On Cuneiform MCRWK reaches 0.903 at $m=10^6$, but then takes 645 s against 25 s for the exact kernel. MCRWK
extends to continuous vertex kernels (reply to Yads, Q1 (e)): on Letter-med and Fingerprint it matches the exact
kernel at $m=10^3$–$10^4$ (0.928 / 0.939 and 0.725 / 0.727, against 0.943 and 0.727) while being 23–24× faster at
$m=10^3$ (12 s vs. 286 s; 17 s vs. 396 s for nine kernels), and stays 4.5–5 points above WL. On Fingerprint
$m=10^2$ already gives 0.724 in 6 s (≈65× faster).
We will report exact and MCRWK accuracy, runtime and the WL baseline on each, and move PTC_MR (where no
edge-label method beats the majority class) and the unlabeled ENZYMES to the appendix.

**W4 — why RWK if WL is often better?** We agree, and we checked it on our datasets. Below is the WL subtree
kernel (Shervashidze et al., 2011) under the protocol of Table 4. We used a unit-diagonal Gram matrix and the same
nested CV and grids, with the number of iterations $h\in\{1,\dots,5\}$ chosen in the inner CV, and took the mean
over three seeds *(prelim., local single-thread run)*:

| | MUTAG | PTC_MR | AIDS | ZINC (RMSE) |
|---|---|---|---|---|
| WL, no labels | 0.871 | 0.578 | 0.981 | 1.703 |
| WL, edge labels only (as our RWK) | 0.869 | 0.581 | 0.984 | 1.294 |
| WL, vertex labels | 0.826 | 0.629 | 0.983 | 0.780 |
| WL, vertex + edge labels | 0.848 | 0.597 | 0.988 | 0.766 |
| Exact RWK (Table 4) | 0.761 | 0.547 | 0.800 | 1.518 |
| Exact RWK, $P$, $C\le10^6$ | 0.823 | 0.559 | 0.938 | — |
| Exact RWK, $A$, $C\le10^6$ | 0.869 | 0.548 | 0.932 | — |
| Constant predictor | 0.665 | 0.558 | 0.800 | 1.988 |

A WL Gram matrix for all $h$ takes 0.03 / 0.05 / 0.5 / 7 s. We will add these rows to Table 4, state explicitly
that RWK is not competitive with WL in accuracy, and cite the broader comparisons (e.g. Kriege et al., 2020). Our
paper does not claim that RWK beats WL; it addresses how to compute the RWK family, which is still in use. (i) Its walk statistics are building blocks of modern models: random-walk positional encodings,
random-walk GNN layers that compute RWKs between input graphs and learnable hidden graphs (Nikolentzos &
Vazirgiannis, 2020), and graph random features. (ii) It handles edge weights, transition probabilities
and continuous vertex kernels natively, while WL needs discrete labels; on point clouds and coordinate graphs
(Cuneiform, Letter, Fingerprint; W3 (iv)) this makes exact RWK 3–9 points more accurate than WL. (iii) Its walk-length profile $\mu_k$ is tunable. We will rewrite
Sec. 5.2 accordingly.

[1] M. Sugiyama, K. Borgwardt. Halting in random walk kernels. NeurIPS 2015.

---

## 4. Response to Reviewer Yads

We thank the reviewer for the positive assessment.

**W1 — scope.** RWK computation is a long-standing problem in kernel methods and graph learning, with recent
work at AISTATS itself: GVoys (Choromanski et al., AISTATS 2025), which we build on. The rebuttal analysis also
yields a result of independent statistical interest. The exact second moment of the importance-sampled estimator
is itself an RWK with a modified operator, which gives an exact, checkable finite-variance condition (general
response, point 2).

**W2 / Q2 — deep learning.** We will expand Sec. 5.2.
(i) Message-passing GNNs are bounded by 1-WL, and walk statistics are a standard way to add structural
information. Random-walk positional and structural encodings (Dwivedi et al., 2022; Rampášek et al., 2022) are
per-graph walk moments of the same kind MCRWK samples.
(ii) Random Walk GNNs (Nikolentzos & Vazirgiannis, NeurIPS 2020) compute RWKs between each input graph and
learnable hidden graphs on the product graph, limited to short walks. MCRWK's shared-length construction gives
unbiased estimates of such terms for longer walks without forming the product graph.
(iii) The explicit MCRWK features are a training-free graph embedding. They can be concatenated with GNN readouts,
and suit small-data regimes, where GNNs are often no better than simple baselines (Errica et al., 2020).
For context, under that fair protocol GNNs do not outperform WL kernels on the standard small benchmarks, e.g.
GIN 84.7 vs. WL 86.7 on MUTAG and 80.0 vs. 85.2 on NCI1 (Nikolentzos et al., JAIR 2021, Table 5).
We will present these as directions, not as results of this paper.

**Q1 — other kernels.** MCRWK needs only $\mu_k\ge0$ with $C=\sum_k\mu_k<\infty$, and is efficient when
$\sum_k k\mu_k<\infty$. Examples:
(a) the exponential kernel, with Poisson $K$, already in our code. In the labeled case its variance is always
finite, since the second moment equals $e^\lambda v^\top e^{\lambda M_q}w^2$. A first run *(prelim., labeled,
$\lambda=1$, protocol of Table 4 with $C\le10^4$, three seeds)*: on MUTAG, Direct reaches 0.729 in 34 s, and MCRWK
reaches 0.661 / 0.672 / 0.686 at $m=10^2/10^3/10^4$ in 0.24 / 1.0 / 9.5 s. Its mean relative error falls from
16% to 7.6% and 1.8%, at the $1/\sqrt m$ rate that a finite variance implies. On PTC_MR every method stays at the
majority class (0.54–0.56);
(b) $p$-step kernels with arbitrary weights on $\{0,\dots,p\}$, recommended by Sugiyama & Borgwardt (2015) to
avoid halting, where $K$ is sampled from a finite distribution;
(c) power-law weights $\mu_k\propto k^{-\alpha}$ with $\alpha>2$;
(d) signed weights: sample $K\propto|\mu_k|$ and multiply by $\mathrm{sign}(\mu_K)$. The estimator stays unbiased,
with $C$ replaced by $\sum_k|\mu_k|$ in the bounds;
(e) continuous vertex kernels. If $g(x,x')=\mathbb E_\omega[\phi_\omega(x)\phi_\omega(x')]$, e.g. random Fourier features
$\phi_\omega(x)=\sqrt2\cos(\omega^\top x+b)$ for a Gaussian $g$, drawing an independent $\omega_t$ for each step gives
the feature $\lambda^{k/2}v^\top D_{\omega_0}WD_{\omega_1}\cdots WD_{\omega_k}w$, $D_\omega=\mathrm{diag}(\phi_\omega(x_i))$, an unbiased
estimate of the RWK with vertex kernel $g$. Edge-label sampling is the special case $\phi_l(x)=\mathbf 1[x=l]/\sqrt{q_l}$.
A first run *(prelim., lengths stratified over $k\le k_{\max}$ with $c^{k_{\max}}<10^{-4}$, nine kernels over
$c$ and the bandwidth chosen in the inner CV, protocol of Table 4, three seeds)*:

| | Letter-med | Fingerprint |
|---|---|---|
| WL, discretized coordinates | 0.883 | 0.674 |
| Exact RWK, Gaussian vertex kernel | 0.943 (286 s) | 0.727 (396 s) |
| MCRWK, $m=10^2$ | 0.904 (6 s) | 0.724 (6 s) |
| MCRWK, $m=10^3$ | 0.928 (12 s) | 0.725 (17 s) |
| MCRWK, $m=10^4$ | 0.939 (82 s) | 0.727 (133 s) |

The Gram-matrix error relative to the spread of the exact kernel falls as $1/\sqrt m$ (0.94 / 0.34 / 0.11 / 0.035 on
Letter-med at $m=10^2/10^3/10^4/10^5$). Even at $m=10^2$ (138 features for $c=0.9$, since every length gets at
least one) MCRWK is ≈50–65× faster than the exact kernel; on Fingerprint it already matches its accuracy, on
Letter-med it is 4 points below it and 2 above WL. *Complexity.* A step of one feature on all graphs at once is one product $X\Omega$, a
cosine and one sparse mat-vec with the block-diagonal adjacency, $O(n_{\rm tot}d+|E|_{\rm tot})$. A feature of length
$k$ takes $k+1$ steps, and with $m_k\propto c^{k/2}$ the mean is $\approx1/(1-\sqrt c)$ steps (1.5 / 3.3 / 19 for
$c=0.1/0.5/0.9$). The Gram matrix therefore costs $O\big(m(1-\sqrt c)^{-1}(n_{\rm tot}d+|E|_{\rm tot})+N^2m\big)$,
linear in the dataset apart from one dense product $FF^\top$, against $O(N^2 r\,\bar n|\bar E|)$ for the pairwise
exact kernel. Compared with discrete labels, only the vertex part of a step grows by the factor $d$. Unlike rare discrete labels, every feature is informative for every pair. We
will add this variant to Sec. 3 and the experiments.
GVoys, in contrast, needs a modulation $f$ with $\sum_j f_jf_{k-j}=\mu_k$, e.g. $f_k=\binom{2k}{k}(\lambda/4)^k$
for the geometric kernel.

---

## 5. Response to the AI review

We thank the reviewer for the very detailed check. We agree with all points and will fix them.

1. **A.2, degree vectors.** Correct. For undirected graphs $\pi\propto\deg$ is the left stationary vector of
   $P$, so $v=\pi$ gives $v^\top P^kw=\pi^\top w$ for all $k$. In the unlabeled case non-degeneracy requires
   $v\neq\pi$ and $w\not\propto\mathbf 1$, so we will remove "a normalized degree distribution works as well". In
   the labeled case the degree choice of A.11 stays non-degenerate, since $P^{(l)}$ is sub-stochastic. We will use
   $n_i$ consistently.
2. **Replicas.** The two replicas share $K_s$ and $L_s$ and are conditionally independent given them. A budget
   $m$ means $m$ shared draws of $(K,L)$ and $2m$ walks per graph. Averaging halves the conditional walk variance
   and the diagonal bias, $\tau_i=\tfrac C2\,\mathbb E[\mathrm{Var}(F_i\mid K,L)]$. We will align Sec. 3.5,
   Algs. 2–3, Eq. (4) and App. A.3. The matched-runtime comparisons with GVoys include both replicas in the timing,
   so they are unaffected.
3. **Complexity.** For unweighted graphs with precomputed degrees and per-label adjacency lists, a step costs
   $O(1)$; our implementation uses a binary search over cached row CDFs, $O(\log\deg)$. The walk time is
   therefore $O(m\bar K)$ per graph, independent of density, as in A.13. We will correct Sec. 3.4 and
   Eqs. (12)–(14), binding $\ell$, and Table 1, where CG/FPI take $O(k(|E_1|N_2+N_1|E_2|))$ time and GVoys
   $O(mN/p_{\rm halt})$ (see the reply to ob6p-W1).
4. **Notation.** We will fix all items:
   - $\mathbf 1/n_i$ after Eq. (1);
   - write $X=\sum_l\lambda P^{(l)}_1XP^{(l)\top}_2+X_0$ with a symbol distinct from $A$, and restrict direct
     Sylvester solvers to $d=1$;
   - $\iota\to i$;
   - separate symbols for the deterministic and the stochastic features;
   - an inner product in (5) and the stochastic second moment in Sec. 5.1;
   - the loop indices in Alg. 2 and "(Alg. 3)" in Sec. 3.3.
5. **Inconsistencies.** We will fix each of them:
   - the repetition count: the scaling runs have 39–42 repetitions per size (37–39 for CG and FPI at $N=8192$),
     so "at least 37" is correct and the "30 repetitions" in the caption of the unlabeled scaling figure is wrong;
   - the MUTAG Direct time: 31 s is from the Gram-matrix experiment (Fig. 2) and 29 s from the application
     experiment (Appendix A); both are correct, and we will say which experiment each number refers to;
   - the Fig. 7 legend, "(7)/(10)";
   - the PTC_MR statement in A.8: $q\propto p$ is the only one of the three highlighted proposals that improves
     over uniform;
   - $d$ vs. $L$, and $W$ vs. $A_\times$;
   - A.11, which will say that no choice lifts the exact kernel or MCRWK meaningfully above the constant
     predictor on PTC_MR and AIDS;
   - Checklist 3(c).
6. **References.** We will add Kashima et al. (2003) and Kriege et al. (2014, 2019). The latter give the exact
   explicit feature map that MCRWK samples by importance sampling, and we will add it as a baseline (general
   response, point 1).
7. **Suggested improvements.** We will add the following to Sec. 3.2, Alg. 3 and App. A.3:
   - the explicit features are ℓ2-normalized to unit norm, matching the unit-diagonal Gram matrix;
   - the relative-error curves and Table 2 substitute $\varepsilon k$ into the absolute bounds;
   - Popoviciu's inequality tightens (6) to $C^2w_\infty^4/(4m)$;
   - $P^{(l)}=D^{-1}A^{(l)}$ with the full degree matrix;
   - isolated vertices are absorbing in the unlabeled case, and have zero rows (the walk is killed) in the
     labeled case;
   - GVoys: each outer sample starts one walk per vertex on each side, i.e. $2N$ walks per graph per outer
     sample, with $p_{\text{halt}}=0.2$, 100/200 outer samples and $O(1)$ anchor lookups.
