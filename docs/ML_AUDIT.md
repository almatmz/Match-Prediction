# Calibration and model audit

The audit is read-only. It does not promote another model, refit the deployed base classifier, or overwrite forecasts. The active version remains `season26-20261128T165322899461`.

Local deliverables: [HTML report](../artifacts/audits/calibration-20261201/report.html), [full JSON](../artifacts/audits/calibration-20261201/report.json), [frozen selection decision](../artifacts/audits/calibration-20261201/selection.json), and CSV prediction tables in the same directory. The HTML report includes Matplotlib figures for model comparison, reliability, and probability tails.

## Findings

### 1. The isotonic component produces unsafe certainty

On the **already inspected** 2025/26 test season, the saved isotonic LightGBM component contains 49 exact-zero probability cells. Nine of those zeros correspond to the outcome that actually happened. Its Log Loss is `1.848972`, compared with `1.049267` for raw LightGBM. Those nine zero-probability cases alone contribute approximately `0.853665` to average Log Loss under the standard finite machine-precision definition.

Class order is correct: H / D / A for the base classifier and the calibrator. The original calibration set contains only 145 matches. Small calibration sets and unregularized isotonic steps are a plausible explanation for the brittle tails; [scikit-learn documents the overfitting risk on small samples](https://scikit-learn.org/stable/modules/calibration.html#isotonic).

The active ensemble itself has no exact-zero probabilities on that saved test. Dixon–Coles receives about 83.6% of its weight and protects the mixture's support. A defect in the isolated calibration component therefore does not imply the entire ensemble has the same Log Loss.

### 2. Original selection scores are optimistic

The original procedure fits ensemble weights and selects the calibration method on the same 109-match March–May block that supplies the selection score. This is permitted as model selection, but the score is not an independent performance estimate. The nested `tuning.calibration_method` metadata also retains the initially fitted sigmoid method while the top-level manifest correctly records the finally selected isotonic method.

The immutable historical manifest was retained for provenance. The audit reports the metadata discrepancy explicitly rather than rewriting an existing model artifact. Future training now records the finally selected method consistently in `tuning.calibration_method` and preserves the initial method separately.

### 3. Separate chronological calibration, blending, and evaluation

The base classifier, its features, November-selected hyperparameters, tuned Elo draw parameter, and DC decay are frozen. No new Optuna search uses test outcomes.

| Evaluation month | Calibration matches | Previous-month blend fitting | Evaluation matches |
| ---------------- | ------------------: | ---------------------------: | -----------------: |
| February 2025    |                  62 |                           41 |                 42 |
| March 2025       |                 103 |                           42 |                 18 |
| April 2025       |                 145 |                           18 |                 50 |
| May 2025         |                 163 |                           50 |                 41 |

Calibration expands from December, reserves the next month for blending, and evaluates the following month. Fitting rows must have `stats_available_at` strictly before the next period begins. All selection inputs are restricted to seasons 2016/17–2024/25. The 2025/26 saved forecasts are loaded only **after** `selection.json` has been written.

Methods compared: raw LightGBM, sigmoid, isotonic, temperature, their DC blends, Elo, DC alone, and league frequencies. The blend optimizer checks the exact endpoints as well as the interior optimum.

### 4. Rolling-validation results

These are **selection-period results on 151 matches**, not new independent test results:

| Recipe                 | Log Loss |  Brier | Accuracy |
| ---------------------- | -------: | -----: | -------: |
| DC + raw LightGBM      |   0.9637 | 0.5765 |    52.3% |
| Dixon–Coles            |   0.9641 | 0.5768 |    52.3% |
| DC + isotonic LightGBM |   0.9653 | 0.5774 |    52.3% |
| Elo                    |   0.9872 | 0.5900 |    53.0% |
| Raw LightGBM           |   0.9951 | 0.5934 |    51.0% |
| Sigmoid LightGBM       |   1.0064 | 0.5995 |    55.0% |
| Isotonic LightGBM      |   1.4415 | 0.6024 |    54.3% |

Sigmoid's higher classification accuracy does not make it the best probabilistic forecaster: its Log Loss is worse. Temperature scaling preserves the raw classifier's argmax and therefore cannot, by itself, make the classifier select draws more often.

The best blend chooses pure DC in the first three windows and approximately 94.2% DC in May. It provides little evidence that the current LightGBM adds useful probability information.

Paired matchday-block bootstrap, 3,000 repetitions:

- Best blend minus Elo: mean Log Loss difference approximately `-0.0235`, 95% interval approximately `[-0.0501, +0.0021]`.
- Best blend minus the chronologically refitted isotonic-blend recipe: approximately `-0.0016`, interval approximately `[-0.0076, +0.0038]`.

Both intervals include zero. They are exploratory validation intervals and are not corrected for multiple comparisons. No statistically established improvement is claimed, and the promotion gate did not pass.

On the previously inspected test, the active ensemble minus Elo difference is approximately `+0.00316`, with a paired interval of `[-0.0160, +0.0224]`; this also does not establish superiority of either model. The isolated calibrated-minus-raw difference is `+0.7997`, with an interval of `[+0.3362, +1.3174]`, consistent with the observed degradation from brittle isotonic tails. These post-hoc comparisons were not used for model selection.

### 5. Draw recognition remains weak

Rolling-validation draw ROC AUC is approximately 0.507 for raw LightGBM and 0.502 for DC, close to the 0.5 constant-ranking baseline. Average draw probabilities and the frequency of draws can look reasonable while the model is poor at identifying **which** fixtures are more draw-prone. Changing an argmax threshold or temperature is not evidence that this discrimination problem has been solved.

## Recommendation

Keep the current serving version until there is stronger evidence for a replacement. Do not increase the LightGBM contribution solely because it is the more complex model. Next research should compare controlled feature ablations and base-classifier changes across additional chronological seasons, with a separate prospective evaluation period for forecasts truly saved before kickoff.

The already reviewed 2025/26 and 2026/27 outcomes cannot become unseen again. No future model should inherit the old model's test metrics. Actual test and validation comparisons, confidence intervals, zero counts, draw ranking metrics, dependency versions, the model checksum, and a canonical selection-data fingerprint are all retained in `report.json`.

Historical publication times are conservative backfill assumptions. The audit verifies the implemented time barriers; it cannot reconstruct every source revision or the complete information available at each historical moment.

## Reproduce

Run the numerical audit and HTML tables in the normal locked Docker environment:

```powershell
docker compose exec api python -m scripts.audit_model
```

Reports are written to `/app/artifacts/audits/<UTC timestamp>/`. Use `--no-posthoc` to avoid reading the previously inspected test forecasts. The CLI never automatically promotes a model.

To reproduce figures, install optional plotting dependencies into a separate data-volume directory and use them only for the audit process:

```powershell
docker compose exec api python -m pip install --target /app/data/audit-plot-deps -c /app/requirements.lock.txt matplotlib==3.10.7
docker compose exec -e PYTHONPATH=/app/data/audit-plot-deps api python -m scripts.audit_model --plots
```

For a local Python environment, `pip install -e ".[audit]"` installs the optional plotting dependency. Temperature calibration requires the locked scikit-learn 1.9.1 environment. Runtime API dependencies are unchanged.

New tests cover availability-aware disjoint periods, invariance to future test labels and database row order, zero-probability reporting without modifying predictions, frozen calibration for all four methods, temperature argmax invariance, blend endpoints, and paired loss-difference direction.

Verification: all **57 tests passed**, including PostgreSQL integration; Ruff passed. The API image was rebuilt and the numerical audit was repeated without plotting dependencies or test-season diagnostics. The selection-data fingerprint and all pooled numerical metrics were identical (maximum difference `0.0`). The active pointer remained unchanged, and readiness/model/fixtures/frontend/proxy endpoints returned HTTP 200. See [machine-readable verification](validation/model-audit-check.json) and [JUnit results](validation/pytest-model-audit.xml).
