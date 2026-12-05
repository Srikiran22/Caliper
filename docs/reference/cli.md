# CLI Reference (`caliper` & `caliper-ui`)

Caliper installs two entry points defined in `pyproject.toml`:

- `caliper` (`caliper.cli:main`): Headless validation, evaluation, drift, bundle signing/verification, and CI release-gate CLI shipped in the `caliper` wheel.
- `caliper-ui` (`caliper.cli:launch_ui`): Optional launcher for the Streamlit workbench (`app.py`, `pages/`, `workbench/`). Installing `caliper[ui]` installs the UI runtime packages (`streamlit`, `plotly`, `statsmodels`), **not** the workbench application source files. `caliper-ui` must run from a Caliper source checkout or with `CALIPER_APP_PATH=/path/to/app.py` set.

## Exit Codes

| Exit Code | Meaning |
|---:|---|
| `0` | Pass / `APPROVED` release decision (`caliper audit`, `evaluate`, `compare-splits`, `drift` warnings allowed unless configured to fail, `verify`, `release check`). |
| `1` | Gate failed (`REJECTED`) or required evidence missing/`SKIPPED` (`INCONCLUSIVE`, including `< 2` valid repeats in `compare-splits` or `[release].inconclusive_exit_code = 1`). |
| `2` | Invalid arguments, unreadable path, invalid `caliper.toml` policy, or missing optional extra (`caliper[data]`, `caliper[security]`, `caliper[ui]`, or missing `app.py` for `caliper-ui`). |
| `3` | Unexpected runtime error (re-run with `--debug` for full Python traceback). |
| `4` | Release bundle resource bound, canonical manifest, SHA-256, Ed25519 signature, or keyring verification failure. |

## Shared Command Flags

Every `caliper <subcommand>` accepts:

- `--policy PATH`: Override policy TOML file (defaults to `./caliper.toml` if present).
- `--json`: Emit canonical JSON output envelope to stdout.
- `--output PATH`, `-o PATH`: Write JSON output envelope to `PATH`.
- `--no-timestamp`: Omit `generated_at` for deterministic byte-identical output.
- `--debug`: Re-raise unexpected runtime exceptions with a Python traceback.

## Subcommands

### `caliper audit`

Audit train/test splits for exact/type-cast duplicate overlap, conflicting labels, entity group/fold leakage, temporal lookahead/embargo/window violations, forbidden post-outcome columns, univariate target proxies, and schema novelty.

Required: `--train PATH`, `--test PATH`
Optional: `--group-col COL`, `--target-col COL`, `--time-col COL`, `--id-col COL`, `--folds COL`, `--prediction-time-col COL`, `--label-end-col COL`, `--exclude-cols COL[,COL...]` (repeatable), `--html PATH`.

### `caliper evaluate`

Run leak-free CV evaluation, cross-fitted binary `sigmoid`/`isotonic` probability calibration (`uniform` or `quantile` ECE + `adaptive_ece`), OOF-frozen threshold selection, dummy baselines, and bounded depth <= 2 worst-slice CIs (cluster/group-resampled when `--strategy group`).

Required: `--data PATH`, `--target COL`
Optional: `--strategy {stratified,iid,group,time}` (default `stratified`), `--group-col COL`, `--time-col COL`, `--id-col COL`, `--exclude-cols COL[,...]` (repeatable), `--slice-cols COL[,...]` (repeatable), `--model NAME` (default `default`), `--problem-type {auto,classification,regression}` (default `auto`), `--test-size FLOAT` (default `0.25`), `--n-splits INT` (default `5`), `--seed INT` (default `42`).

### `caliper compare-splits`

Measure paired validation optimism (`naive - safe`) against group or chronological splitting.

- For `strategy="group"`, reports paired 95% Student-$t$ intervals (`ci_method = "student_t"`).
- For `strategy="time"`, samples both naive random and chronological splits from the identical `[0, end_pos)` prefix pool and reports Bartlett overlap-adjusted HAC Student-$t$ intervals (`ci_method = "overlap_hac_t"`, recording `window_overlap_fraction` and `effective_sample_size`). Overlapping-window HAC adjustment approximates autocorrelation across rolling cutoffs and can remain noisy with few windows.
- Completing `< 2` valid repeats fails closed (`INCONCLUSIVE`, exit code `1`).

Required: `--data PATH`, `--target COL`
Optional: `--group-col COL`, `--time-col COL`, `--id-col COL`, `--exclude-cols COL[,...]` (repeatable), `--strategy {auto,group,time}` (default `auto`), `--model NAME` (default `random_forest`), `--problem-type {auto,classification,regression}` (default `auto`), `--metric NAME`, `--test-size FLOAT` (default `0.25`), `--repeats INT` (default `10`), `--seed INT` (default `42`).

### `caliper drift`

Compare `--current PATH` against `--reference PATH` or a saved JSON `--profile PATH` (`WARN` by default unless `fail_on_drift = true` or a column in `critical_features` shifts).

Required: `--current PATH` (unless `--save-profile PATH` only) paired with `--reference PATH` or `--profile PATH`
Optional: `--save-profile PATH`, `--target-col COL`, `--id-col COL`, `--exclude-cols COL[,...]` (repeatable), `--multivariate` (5-fold domain classifier AUC check), `--seed INT` (default `42`).

### `caliper keygen`

Generate an Ed25519 private key PEM outside any bundle directory and optionally register the public key in a pinned `trusted-keys.json` keyring (`caliper[security]`).

Required: `--key-id ID`, `--private-key PATH`
Optional: `--keyring PATH`, `--not-before ISO8601`, `--not-after ISO8601`.

### `caliper package`

Assemble and sign a release bundle directory (`model.joblib`, `model_card.json`, evidence JSONs, canonical RFC 8785 `manifest.json`, and `manifest.sig`).

Required: `--audit PATH`, `--evaluation PATH`, `--model PATH`, `--output-dir DIR`
Optional: `--drift PATH`, `--feature-schema PATH`, `--key PATH`, `--key-id ID`, `--allow-unsigned`.

### `caliper verify`

Enforce bundle file-count/byte bounds, Ed25519 signature against `--keyring`, and SHA-256 digests strictly before deserialization. Fails closed with exit code `4`.

Positional: `bundle`
Optional: `--keyring PATH`, `--allow-unsigned`.

### `caliper release check`

Re-verify a release bundle and evaluate `[release]` rules (`required_checks`, `require_signature`, `fail_on_warning`, `inconclusive_exit_code`) to emit `APPROVED`, `REJECTED`, or `INCONCLUSIVE`.

Positional: `bundle`
Optional: `--keyring PATH`.

### `caliper-ui`

Pass `--help` / `-h` to print the source-checkout/`CALIPER_APP_PATH` contract and extra arguments forwarded to `streamlit run app.py`.
