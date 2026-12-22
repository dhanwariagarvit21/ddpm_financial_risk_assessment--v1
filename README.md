# Can a Diffusion Model Improve VaR? A Diagnostic Case Study

**Research question:** Parametric VaR (Gaussian / Student-t) misses regime-dependent
tail shape; historical simulation ignores current market conditions. Can a
conditional generative model — a DDPM trained on GARCH-standardized Nifty 50
residuals — learn the *shape* of tomorrow's shock distribution from today's
market state, while GARCH handles its *scale*, and produce better-calibrated
VaR and Expected Shortfall than classical methods?

**Honest headline finding:** In the pipeline as built, **no — and the reason is
instructive.** A rank-based quantile-mapping step I added to fix the DDPM's
broken output scale mathematically cancels the diffusion model: the backtest
validates GARCH + filtered historical simulation, a classical method, and the
DDPM's contribution is unproven. This README documents the system, the
diagnosis, and the experiment that would settle the question. I'd rather show
that reasoning than a backtest pass I can't defend.

> **Status:** research prototype / diagnostic case study. The evaluation
> protocol has known flaws (disclosed below) and results are not yet
> reproducible from a fresh clone. The roadmap is the fix list, in order.

---

## Key finding: the quantile map cancels the DDPM

The DDPM's raw samples had the wrong absolute scale — in the saved notebook
output, the generated 5th percentile was **+0.026** against a target of
**−1.73**, i.e. the generated distribution was a narrow blob near zero. My fix
was empirical quantile mapping: replace each generated sample by the training
residual at its rank quantile (`apply_quantile_map` in
`ddpm_backtest/sampling_utils.py`).

That fix destroys the thing being tested. For a fixed number of paths `n`, the
ranks are always the same set — {(0.5)/n, (1.5)/n, …, (n−0.5)/n} — regardless of
what the network generated. So the mapped sample multiset is **identical every
day**: a deterministic set of training-residual quantiles. It follows that

```
VaR95(day) = (5th pct of training residuals) × garch_vol(day)
VaR99(day) = (1st pct of training residuals) × garch_vol(day)
```

The conditioning features, regime label, guidance scale, and the network
itself have **zero effect** on VaR, ES, or the PIT histogram (beyond
tie-breaking). Per-day rank mapping preserves ordering *within* a day but
erases all *cross-day* variation in distributional shape — which was exactly
the conditional-shape hypothesis the project set out to test. What remains is
filtered historical simulation (FHS) with a GARCH scale: respectable, but
classical, and it needs no neural network.

Two compounding facts make this worse, not better:

- The raw DDPM output had collapsed toward zero, so even the rank ordering the
  map "preserves" was mostly noise.
- The quantile map was accidentally built from the first 64% of the data, not
  the training split (the notebook slices 80%, and `build_quantile_map` slices
  80% again).

**Lesson I take from this:** a calibration step that forces your generated
distribution to match the empirical one by construction cannot then be
validated by a backtest of that same distribution. The pass was guaranteed by
the construction, not earned by the model.

---

## What I built

The design splits the problem the way risk models usually should: **GARCH for
scale, generative model for shape.**

**Volatility scale — rolling GJR-GARCH.** Conditional daily volatility from a
GJR-GARCH specification (asymmetric leverage term) refit on a rolling 500-day
window through the test period — walk-forward, so each day's forecast uses
only past data. (An earlier version of this README claimed fixed-parameter
GARCH(1,1) fit on training data only; the code does the rolling GJR version,
which is more defensible but was misdocumented.)

**Shock shape — tabular conditional DDPM.** The network learns GARCH-standardized
residuals (`target_return / garch_vol`) rather than raw returns, so it models
skewness, excess kurtosis, and regime-dependent tails after the volatility
envelope is removed.

- **Conditioning:** 33 features — lagged and cumulative returns, realized-vol
  windows and ratios, VIX, RSI and RSI velocity, rolling skew/kurtosis,
  volume spike, GARCH vol, a continuous regime score plus binary regime
  label, and sinusoidal calendar encodings. Scalers are fit on the training
  split only; the regime score is properly lagged. (Feature timing is not
  perfectly uniform — some return features are shifted an extra day relative
  to the forecast origin; see Limitations.)
- **Regime score:** soft stress indicator in [0, 1] combining price stress
  (distance below SMA-200), realized-vol percentile, skew stress, and VIX
  percentile with fixed weights (0.30 / 0.30 / 0.20 / 0.20).
- **Architecture:** market encoder (→64-dim) + time encoder (→32-dim) fused
  into a conditioning embedding; 3-layer FiLM-modulated MLP backbone
  (128 hidden units, identity-initialized FiLM so conditioning starts
  neutral); classifier-free guidance training with 15% conditioning dropout.
- **Diffusion setup:** cosine noise schedule, T=100 steps, **x0-prediction**
  (the network predicts the clean residual, not ε — earlier docs said ε),
  SNR-weighted Smooth-L1 loss, EMA of weights with decay **0.999** for
  sampling, chronological 80/10/10 split, early stopping on validation loss.

**Inference (as built):** sample residuals by reverse diffusion → inverse
scaler transform → quantile map to training residuals → multiply by the day's
GARCH vol → read off VaR95 / VaR99 / ES from the simulated paths. The quantile
map step is the problem described above; it is documented here because it is
what the code does, not because it should stay.

---

## Backtest design — and what it does and doesn't prove

The evaluation vocabulary is the standard VaR backtesting toolkit:

- **Kupiec proportion-of-failures** — is the breach rate consistent with the
  nominal level? (Note: the code currently uses a two-sided binomial test,
  related to but not identical with the Kupiec LR test; fixing this is on the
  roadmap.)
- **Christoffersen independence** — are breaches clustered in time? The LR
  implementation here is essentially correct.
- **Engle–Manganelli dynamic quantile (DQ) test** — regress hits on lagged
  hits and VaR. As implemented, hits are not demeaned by the nominal rate α,
  so the test is misspecified and tends to reject for the wrong reason.
- **PIT histogram** — uniformity eyeballed only; no KS/Berkowitz test yet.

What a pass would prove, even with a clean protocol: that the *pipeline's*
breach rate is roughly calibrated. What it cannot prove — and what I
originally claimed — is that the DDPM adds anything, because (a) the quantile
map removes the DDPM from the output, and (b) there are **no baselines**: no
GARCH-Normal/t VaR, no plain historical simulation, and crucially no GARCH-FHS
comparison, which per the key finding *is* the effective model.

**On the numbers previously shown here:** an earlier README reported 17/263
VaR95 breaches and VaR99 p = 1.000. Those figures come from an unrecorded run;
the saved notebook's test set is 257 days with the final evaluation cells
unexecuted, so the numbers are **not reproducible from this repo** and I have
removed them as results. Also note the statistical power problem: 257 test
days imply ~2.6 expected VaR99 breaches, so "passing" Kupiec at 99% is nearly
guaranteed regardless of model quality. ES is computed but never backtested.

---

## Limitations & evaluation-protocol issues

Disclosed plainly, roughly in order of severity:

1. **Quantile mapping cancels the model** (above). The central claim of the
   original project — conditional diffusion improves VaR — is untested, not
   confirmed.
2. **Raw DDPM output collapsed.** Generated scale was off by orders of
   magnitude; suspects include the x0 clamp (±3 in scaled space truncates
   genuine tail residuals), SNR weighting on an x0-prediction objective,
   reverse-step variance simplification (β_t instead of β̃_t), truncated
   initial noise, and a CFG "unconditional" pass that still receives time
   features. Not yet diagnosed individually.
3. **Undisclosed breach scaling.** The final ensemble widens VaR by 20% the
   day after a breach (`breach_scale=1.2`). The timing is legitimate (uses
   yesterday's outcome), but it was undocumented, unjustified, and it
   directly flatters the Christoffersen independence test.
4. **Test set used during development.** Temperature, guidance scale, and
   clamping choices were tuned with visibility into test performance (one
   saved plot is literally named "no clamp"), so "out-of-sample" is
   compromised. Guidance was effectively off (1.0) in the final run despite
   the CFG machinery.
5. **No baselines or ablation** (above), and weak power at VaR99.
6. **Documentation drift** — GARCH vs GJR, ε- vs x0-prediction, EMA decay,
   and file listings in the old README did not match the code. Corrected in
   this version; the code is the source of truth.
7. **Feature-timing inconsistency:** target is next-day return, but lagged
   return features are shifted an extra day while volume/GARCH use data
   through today, so the forecast origin is muddled. Minor boundary leakage:
   the last training row's target is the first validation day's return (no
   purge). No leakage through scalers or regime construction.
8. **Capacity vs data:** ~117k parameters on ~2,052 training rows with 33
   highly collinear features and no feature ablation. Validation loss uses
   fresh random timesteps/noise each epoch, so early stopping partly chases
   noise.

## Reproducibility status (honest)

Not currently reproducible from a fresh clone:

- `requirements.txt` is unpinned and incomplete (missing `yfinance`, `arch`,
  `scipy`, `statsmodels`, all imported); `settings.ini` lists a different set.
- Data is downloaded live from Yahoo Finance at import time
  (`data_loaders.py` executes a download on import); no cached snapshot or
  fixed-date download script.
- The checkpoint (`nbs/best_model.pt`) is a bare state_dict — no scalers,
  quantile map, or config — so it cannot reproduce inference alone.
- Training lives in notebooks, duplicated across three of them with drift;
  `ddpm_backtest/tests.py` contains backtest functions, not unit tests, and
  has broken imports as a module. There is no CI.

Fixing this is roadmap item 4, after the science questions — but until then,
treat every number in the notebooks as illustrative, not verified.

---

## Roadmap

In the order I'd actually do them:

1. **Run the ablation that matters.** GARCH-FHS vs GARCH-t vs historical
   simulation vs DDPM *without* quantile mapping, scored by pinball loss at
   95/99 and CRPS — proper scoring rules, not just Kupiec pass/fail. If the
   DDPM can't beat FHS, say so in the README. That negative result, cleanly
   established, is worth more than the current pass.
2. **Fix or remove the quantile map.** Diagnose the raw-output collapse
   (clamp, loss weighting, reverse variance, guidance) until generated scale
   is sane on validation data. If any calibration map is retained, use a
   single global monotone map fit on validation that preserves cross-day
   shape differences, and disclose it.
3. **Clean evaluation protocol.** Freeze all hyperparameters (including
   dropping or justifying breach scaling) on validation; one untouched test
   run; correct Kupiec LR and DQ demeaning; ES backtest; breach-rate
   confidence intervals; reconcile every reported number with a saved,
   executed run.
4. **Reproducibility pack.** Pinned complete requirements, cached data
   snapshot or fixed-date download script, config file, seed control,
   checkpoint bundle (weights + scalers + config), training moved from
   notebooks into the package, unit tests for the schedule / noising /
   backtest statistics, and a "Run it" section verified from a fresh clone.
5. **Then, extensions:** multi-step path generation for horizon VaR,
   Student-t innovations in the GARCH stage, and regime-conditional
   evaluation (does shape conditioning help specifically in stress regimes,
   where FHS is weakest?).

---

## Repo guide

```
ddpm_backtest/
  data_loaders.py     feature engineering, GJR-GARCH vol, splits, scalers
  models.py           FiLM-conditioned tabular DDPM network
  noising_time.py     cosine schedule, forward noising (x0 target)
  diffusion_utils.py  EMA, training utilities
  sampling_utils.py   reverse diffusion, quantile map, VaR/ES extraction
  tests.py            backtest statistics (Kupiec-style, Christoffersen, DQ)
                      — not unit tests; known issues listed above
nbs/                  notebooks: exploration, training, full pipeline + backtests
                      (complete_implementation_... is the end-to-end run)
plots/                saved backtest figures from development runs
```

## Skills demonstrated

Generative modelling (DDPM design: cosine schedule, FiLM conditioning, CFG,
EMA) · volatility modelling (GJR-GARCH, filtered historical simulation) ·
risk measurement (VaR/ES, Kupiec / Christoffersen / DQ backtesting, PIT
diagnostics) · PyTorch, pandas, `arch` · and — the point of this rewrite —
diagnosing when a pipeline's validation is circular, and saying so.
