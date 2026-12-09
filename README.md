# Aware

Repository for the AWARe biometric authentication project.

## Environment setup

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Clarkson II data access and placement

This project uses the [Clarkson University Keystroke Dataset II](https://ieeexplore.ieee.org/ielaam/8423754/9205179/9123909-aam.pdf?tag=1).
The dataset is not redistributed in this repository. Request access from
Clarkson CITeR by contacting `citer@clarkson.edu` and identifying the
Clarkson II release; access requires an agreement with the dataset authors.
After approval, place the extracted raw user files under:

```text
filtered_dataset/
```

The preprocessing notebooks also accept a sibling `clarkson2/` directory;
`filtered_dataset/` is the default path used by the current checkout.

Do not commit the raw archive, extracted event logs, or generated model data.
The `.gitignore` rules exclude local data and generated outputs.

For the course submission, the implementation ZIP must contain code and
configuration only. Do not include `ClarksonI/`, `KBOC/`, `filtered_dataset/`,
the raw Clarkson archives, or generated dataset/model-output directories.
The final paper is submitted separately as
`output/pdf/final_report.pdf`.

## Repository map and reproducibility workflow

- `clarkson2_preprocessing/`: Jupyter notebooks for schema validation,
  anomaly investigation, threshold sensitivity, event features, cleaning,
  windowing, chronological splitting, and normalization.
- `clarkson2_attention_model/`: sequence preparation and the attention-model
  training baseline.
- `clarkson2_30day_model/`: 30-day dataset construction, baseline evaluation,
  longitudinal stage evaluation, drift analysis, causal tracing, ROME-style
  editing, and report-figure generation.
- `scripts/make_rubric_figures.py`: creates the report correlation matrix,
  univariate hold-time figure, class/window-balance figure, and threshold plot.

Run commands from the repository root unless noted otherwise:

```bash
python clarkson2_30day_model/build_30day_dataset.py
python clarkson2_attention_model/prepare_sequences.py
python clarkson2_attention_model/train_attention.py --seed 228
python clarkson2_30day_model/evaluate_remaining_stages.py
python clarkson2_30day_model/validate_protocol.py
python clarkson2_30day_model/fine_tuning.py --epochs 5 --seeds 228 229 230
python clarkson2_30day_model/analyze_user_drift.py
python clarkson2_30day_model/causal_trace_stage1.py
python clarkson2_30day_model/model_editing.py --v-steps 20 --adaptation-size 64 --replay-size 64
python scripts/make_rubric_figures.py

### Reproduce Checkpoint 2/3 report

The single report command runs the validation tests, rebuilds the corrected
FIFO dataset and model, runs the three-seed fine-tuning comparison and ROME,
regenerates audits/figures, writes the TeX report, and compiles the PDF:

```powershell
python scripts/reproduce_checkpoint.py --epochs 1
```

To regenerate only the report-facing artifacts from existing model outputs:

```powershell
python scripts/reproduce_checkpoint.py --skip-experiments
```

The stable report outputs are
`output/latex/final_report.tex` and
`output/pdf/final_report.pdf`. Protocol audits are under
`clarkson2_30day_model/results/protocol_audit/`, fine-tuning outputs under
`clarkson2_30day_model/results/fine_tuning/`, and error-analysis artifacts
under `clarkson2_30day_model/results/error_analysis/`.
```

The main saved artifacts are under
`clarkson2_30day_model/results/`, including `attention_metrics.json`,
`remaining_stage_metrics.csv`, `user_drift_summary.json`, causal-tracing
outputs, and model-editing metrics. Report figures are written to
`clarkson2_30day_model/figures/`.

## Corrected pairing and checkpoint validation

Rebuild the cleaned event files with stable pair identifiers and compare FIFO,
LIFO, and conservative non-overlap policies with:

```powershell
python clarkson2_preprocessing/rebuild_clean_dataset.py
python clarkson2_30day_model/build_30day_dataset.py
python clarkson2_attention_model/prepare_sequences.py --data-dir clarkson2_30day_model/outputs/final_clean_dataset --out-dir clarkson2_30day_model/results
```

The selected FIFO policy now updates release state before computing the next
release-to-press interval. `pairing_policy_audit.csv` records policy quality
metrics without using model performance. `validate_protocol.py` produces the
fixed-global versus locally optimized threshold table and split-integrity audit
under `clarkson2_30day_model/results/protocol_audit/`.

Fine-tuning uses Stage 1 only and holds out Stages 2 and 3. It compares full
fine-tuning, last-layer tuning, and LoRA against the existing ROME results;
outputs are under `clarkson2_30day_model/results/fine_tuning/`.

## Clarkson II preprocessing

The [`clarkson2_preprocessing`](clarkson2_preprocessing) folder contains the completed Clarkson II data-preparation notebooks:

- validation and timestamp normalization
- anomaly investigation
- event-level feature extraction
- hold-time threshold sensitivity analysis
- cleaning, windowing, chronological splitting, normalization, and verification-trial generation

The raw Clarkson II dataset and generated output artifacts are intentionally not stored in this repository. See `clarkson2_preprocessing/Progress.txt` for the current processing results and output locations.
### Longitudinal drift figure

After the saved longitudinal metrics artifact is available, run:

```bash
python clarkson2_30day_model/make_drift_metrics_figure.py
```

This writes `clarkson2_30day_model/figures/longitudinal_drift_metrics.png`, which plots EER, FAR, and FRR for the 30-day test and Stages 1--3. The script fails if the metrics artifact does not contain measured `stage`, `eer`, `far`, and `frr` fields; it does not infer EER from fixed-threshold FAR/FRR.
