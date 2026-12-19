# CLI Reference (`caliper` & `caliper-ui`)

Caliper installs two entry points defined in `pyproject.toml`:

- `caliper` (`caliper.cli:main`): Headless validation, evaluation, drift, bundle signing/verification, and CI release-gate CLI shipped in the `caliper` wheel. Accepts `--version` at the root command.
- `caliper-ui` (`caliper.cli:launch_ui`): Optional launcher for the Streamlit workbench (`app.py`, `pages/`, `workbench/`). Installing `caliper[ui]` installs UI runtime packages (`streamlit`, `plotly`, `statsmodels`), **not** the workbench source files. `caliper-ui` must run from a source checkout or with `CALIPER_APP_PATH=/path/to/app.py`.

See [Exit Codes](exit-codes.md) for process status meanings across commands.

## Shared Command Flags

Every `caliper <subcommand>` (`audit`, `evaluate`, `compare-splits`, `drift`, `keygen`, `package`, `verify`, `release check`) accepts:

- `--policy POLICY`: Optional TOML policy file overriding gate thresholds (defaults to `./caliper.toml` if present).
- `--json`: Emit machine-readable JSON output to stdout.
- `--output OUTPUT`, `-o OUTPUT`: Optional file path to write the JSON output envelope.
- `--no-timestamp`: Omit `generated_at` timestamp for deterministic byte-identical output.
- `--debug`: Re-raise unexpected runtime exceptions with a full Python traceback.

## Subcommands

### `caliper audit`

Audit train/test splits for exact/type-normalized duplicate overlap, conflicting labels, entity group/fold leakage, temporal lookahead/embargo/window violations, forbidden post-outcome columns, univariate target proxies, and schema novelty.

```text
caliper audit --train TRAIN --test TEST [options]
```

| Flag | Default | Description |
|---|---|---|
| `--train TRAIN` | Required | Path to training split file. |
| `--test TEST` | Required | Path to test split file. |
| `--group-col GROUP_COL` | `None` | Entity/group column checked for cross-split leakage. |
| `--target-col TARGET_COL` | `None` | Target column excluded from exact duplicate comparison. |
| `--time-col TIME_COL` | `None` | Monotonic timestamp/order column checked for future-row lookahead. |
| `--id-col ID_COL` | `None` | Row identifier column excluded from duplicate feature comparison. |
| `--folds FOLDS_COL` | `None` | CV fold identifier column checked for cross-fold group leakage. |
| `--prediction-time-col COL` | `None` | Prediction timestamp column checked against observation and label windows. |
| `--label-end-col COL` | `None` | Training label-window end timestamp checked against test start. |
| `--exclude-cols COL[,COL...]` | `[]` | Post-outcome or forbidden column(s) (comma-separated or repeatable). |
| `--html HTML_PATH` | `None` | Write a standalone HTML audit summary. |

> **Policy/SDK-only options:** `min_time_gap`, `allow_boundary_ties`, `max_duplicate_overlap_rate`, `max_conflicting_label_rows`, `max_shared_groups`, `max_future_leak_rows`, `max_null_rate`, and `promote_warnings` are configured via `caliper.toml` (`[audit]`) or the Python SDK (`caliper.audit(...)`).

### `caliper evaluate`

Run leak-free outer split and CV evaluation, cross-fitted binary `sigmoid`/`isotonic` probability calibration (`uniform` or `quantile` ECE + `adaptive_ece`), OOF-frozen threshold tuning, dummy baselines, and bounded depth <= 2 worst-slice CIs.

```text
caliper evaluate --data DATA --target TARGET [options]
```

| Flag | Default | Description |
|---|---|---|
| `--data DATA` | Required | Path to full tabular dataset file. |
| `--target TARGET` | Required | Target column name. |
| `--strategy {stratified,iid,group,time}` | `stratified` | Outer holdout and CV splitting strategy. |
| `--group-col GROUP_COL` | `None` | Group/entity column for `strategy=group`. |
| `--time-col TIME_COL` | `None` | Timestamp/order column for `strategy=time`. |
| `--id-col ID_COL` | `None` | Row identifier column excluded from features. |
| `--exclude-cols COL[,COL...]` | `[]` | Forbidden/excluded column(s) (comma-separated or repeatable). |
| `--slice-cols COL[,COL...]` | `[]` | Pre-specified cohort column(s) for worst-slice evaluation. |
| `--model MODEL` | `default` | Estimator name (`default` resolves to `logistic_regression` for classification or `ridge` for regression; also supports `random_forest`, `gradient_boosting`, `decision_tree`, `ridge_regression`, `linear_regression`). |
| `--problem-type {auto,classification,regression}` | `auto` | Task type resolution mode. |
| `--test-size TEST_SIZE` | `0.25` | Holdout fraction in `[0.05, 0.50]`. |
| `--n-splits N_SPLITS` | `5` | Number of outer CV folds. |
| `--seed SEED` | `42` | Deterministic random seed. |

### `caliper compare-splits`

Measure paired evaluation optimism (`naive - safe`) against group or chronological splits. For `strategy="time"`, samples naive random splits from the identical `[0, end_pos)` prefix pool and reports Bartlett overlap-adjusted HAC Student-$t$ intervals (`overlap_hac_t`). Completing `< 2` valid repeats fails closed (`INCONCLUSIVE`, exit code `1`).

```text
caliper compare-splits --data DATA --target TARGET [options]
```

| Flag | Default | Description |
|---|---|---|
| `--data DATA` | Required | Path to full tabular dataset file. |
| `--target TARGET` | Required | Target column name. |
| `--group-col GROUP_COL` | `None` | Group/entity column for grouped splitting. |
| `--time-col TIME_COL` | `None` | Timestamp/order column for chronological splitting. |
| `--id-col ID_COL` | `None` | Row identifier column excluded from features. |
| `--exclude-cols COL[,COL...]` | `[]` | Forbidden/excluded column(s). |
| `--strategy {auto,group,time}` | `auto` | Safe split strategy paired against naive random splits. |
| `--model MODEL` | `random_forest` | Built-in estimator name. |
| `--problem-type {auto,classification,regression}` | `auto` | Task type resolution mode. |
| `--metric METRIC` | `None` | Explicit metric (e.g. `roc_auc`, `f1_macro`, `r2`, `rmse`). |
| `--test-size TEST_SIZE` | `0.25` | Holdout fraction in `[0.05, 0.50]`. |
| `--repeats REPEATS` | `10` | Number of paired seed/window repeats. |
| `--seed SEED` | `42` | Base deterministic seed. |

### `caliper drift`

Compare `--current` against `--reference` or a saved JSON `--profile` (`WARN` by default unless `fail_on_drift = true` or a column in `critical_features` drifts).

```text
caliper drift [--reference REFERENCE | --profile PROFILE] --current CURRENT [options]
caliper drift --reference REFERENCE --save-profile SAVE_PROFILE [options]
```

| Flag | Default | Description |
|---|---|---|
| `--reference REFERENCE` | `None` | Path to reference dataset file. |
| `--current CURRENT` | `None` | Path to current dataset file. |
| `--profile PROFILE` | `None` | Path to saved JSON reference profile. |
| `--save-profile SAVE_PROFILE` | `None` | Optional JSON path to save reference profile statistics. |
| `--target-col TARGET_COL` | `None` | Optional target column name (ground-truth note only). |
| `--id-col ID_COL` | `None` | Identifier column excluded from drift. |
| `--exclude-cols COL[,COL...]` | `[]` | Excluded column(s). |
| `--multivariate` | `False` | Enable opt-in 5-fold domain-classifier AUC drift check. |
| `--seed SEED` | `42` | Deterministic random seed. |

### `caliper keygen`

Generate an Ed25519 private key PEM outside any bundle directory and optionally register its public key in a pinned `trusted-keys.json` keyring (`caliper[security]`).

```text
caliper keygen --key-id KEY_ID --private-key PRIVATE_KEY [options]
```

Options: `--keyring KEYRING`, `--not-before NOT_BEFORE` (ISO-8601 UTC), `--not-after NOT_AFTER` (ISO-8601 UTC).

### `caliper package`

Assemble and sign a release bundle directory from audit/evaluation evidence and a trained model.

```text
caliper package --audit AUDIT --evaluation EVALUATION --model MODEL --output-dir OUTPUT_DIR [options]
```

Options: `--drift DRIFT`, `--feature-schema FEATURE_SCHEMA`, `--key PRIVATE_KEY`, `--key-id KEY_ID`, `--allow-unsigned`.

### `caliper verify`

Enforce bundle bounds, Ed25519 signature against `--keyring`, and SHA-256 hashes strictly before any deserialization. Fails closed with exit code `4`.

```text
caliper verify [--keyring KEYRING] [--allow-unsigned] bundle
```

### `caliper release check`

Re-verify a release bundle and evaluate `[release]` rules (`required_checks`, `require_signature`, `fail_on_warning`, `inconclusive_exit_code`) to emit `APPROVED`, `REJECTED`, or `INCONCLUSIVE`. Writes `release_decision.json` in the current working directory unless `--output` specifies a different destination.

```text
caliper release check [--keyring KEYRING] bundle
```

### `caliper-ui`

Pass `--help` / `-h` to print the source-checkout / `CALIPER_APP_PATH` contract and forward extra arguments to `streamlit run app.py`.
