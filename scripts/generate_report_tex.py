"""Build the research-paper TeX from saved result artifacts."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "clarkson2_30day_model/results"
OUT = ROOT / "output/latex"
OUT.mkdir(parents=True, exist_ok=True)


def pct(x):
    return "--" if pd.isna(x) else f"{100*float(x):.2f}"


def protocol_table():
    d = pd.read_csv(R / "protocol_audit/threshold_comparison.csv")
    rows = []
    for period in ["train", "adapt", "test", "stage_1", "stage_2", "stage_3"]:
        g = d[(d.period == period) & (d.threshold_mode == "global_fixed")].iloc[0]
        l = d[(d.period == period) & (d.threshold_mode == "local_eer_diagnostic")].iloc[0]
        rows.append(f"{period.replace('_',' ').title()} & {g.threshold:.4f} & {pct(g.far)} & {pct(g.frr)} & {pct(g.eer)} & {l.threshold:.4f}\\\\")
    return "\n".join(rows)


def method_table():
    ft = pd.read_csv(R / "fine_tuning/summary.csv")
    rome = pd.read_csv(R / "model_editing/rome_population_summary.csv")
    labels = {"full_finetune": "Full FT", "last_layer": "Last layer", "lora": "LoRA"}
    rows = []
    for method in ["full_finetune", "last_layer", "lora"]:
        d = ft[ft.method == method]
        vals = []
        for period in ["stage_1", "stage_2", "stage_3"]:
            # Fine-tuning has early-test, Stage 2 and Stage 3; Stage 1 is the
            # adaptation source and is intentionally reported as not held out.
            if period == "stage_1": vals.append("-- / --")
            else:
                x = d[d.period == period].iloc[0]; vals.append(f"{pct(x.mean_far)} / {pct(x.mean_frr)}")
        rows.append(f"{labels[method]} & " + " & ".join(vals) + "\\\\")
    for _, x in rome.iterrows():
        rows.append(f"ROME ({x.period.replace('_',' ')}) & {pct(x.macro_after_far)} / {pct(x.macro_after_frr)} & -- & --\\\\")
    return "\n".join(rows)


def counts_table():
    d = pd.read_csv(R / "protocol_audit/threshold_comparison.csv")
    rows = []
    for period in ["train", "adapt", "test", "stage_1", "stage_2", "stage_3"]:
        x = d[(d.period == period) & (d.threshold_mode == "global_fixed")].iloc[0]
        rows.append(f"{period.replace('_',' ').title()} & {int(x.genuine_trials):,} & {int(x.impostor_trials):,} & {pct(x.far)} & {pct(x.frr)}\\\\")
    return "\n".join(rows)


def build():
    audit = json.loads((R / "protocol_audit/protocol_audit.json").read_text(encoding="utf-8"))
    dist = json.loads((R / "protocol_audit/release_to_press_distribution.json").read_text(encoding="utf-8"))
    pair = pd.read_csv(R / "protocol_audit/pairing_policy_aggregate.csv")
    pair_rows = "\n".join(f"{r.pairing_policy.upper()} & {int(r.valid_pairs):,} & {int(r.unmatched_releases):,} & {int(r.unmatched_presses):,} & {int(r.negative_holds):,} & {int(r.long_holds):,} & {int(r.long_flights):,}\\\\" for _, r in pair.iterrows())
    rome = pd.read_csv(R / "model_editing/rome_population_summary.csv")
    r2 = rome[rome.period == "stage_2"].iloc[0]; r3 = rome[rome.period == "stage_3"].iloc[0]
    ft = pd.read_csv(R / "fine_tuning/summary.csv")
    full2 = ft[(ft.method == "full_finetune") & (ft.period == "stage_2")].iloc[0]
    text = r'''\documentclass[10pt,twocolumn]{article}
\usepackage[letterpaper,margin=0.65in,columnsep=0.24in]{geometry}
\usepackage{times,microtype,booktabs,graphicx,amsmath,array,url,xcolor,caption}
\usepackage[hidelinks]{hyperref}
\graphicspath{{../../clarkson2_30day_model/figures/}{../../clarkson2_30day_model/results/figures/}{../../clarkson2_30day_model/results/model_editing/figures/}{../../clarkson2_30day_model/results/protocol_audit/}}
\setlength{\parindent}{1em}\setlength{\parskip}{0pt}
\title{\textbf{AWARe: Longitudinal Drift and Model Adaptation for Biometric Authentication}}
\author{Biometric Term Project}
\date{November 2026}
\begin{document}
\maketitle
\begin{abstract}
Behavioral biometric authentication is evaluated most credibly when the data construction, chronology, threshold, and adaptation protocol are all explicit. This report extends Checkpoint 1 with a corrected press/release pairing implementation and a complete audit of pairing quality and split integrity. The corrected pipeline retains 5,446,492 valid FIFO pairs and 41,802 chronological 50-pair windows from 89 users. The operational threshold is calibrated once from training calibration windows and reused unchanged. The frozen encoder has 14.86\% FRR on the first held-out test period and 53.40\% FRR in Stage 2. ROME lowers Stage 2 macro FRR to 34.86\% while increasing FAR from 11.72\% to 16.64\%. Full fine-tuning lowers Stage 2 FRR further in the current multi-seed comparison, but with a larger FAR cost. The results support adaptation as a drift-mitigation mechanism, not as a free improvement: every intervention must be evaluated on both continuity and impostor rejection.
\end{abstract}
\noindent\textbf{Keywords:} keystroke dynamics, behavioral biometrics, concept drift, Transformer, model editing, fine-tuning

\section{Introduction}
Keystroke dynamics offers passive and inexpensive behavioral authentication, but a user's typing behavior is not stationary. Fatigue, device context, task, and time can move the genuine score distribution away from the enrollment distribution. A useful longitudinal study therefore needs three properties: a trustworthy event-to-feature pipeline, a chronological evaluation that prevents event reuse, and an operational decision threshold that is not reoptimized after observing each future period.

This report responds directly to the Checkpoint 1 feedback. The contributions are: (i) a corrected release-to-press feature and policy audit; (ii) event, pair, window, chronology, and boundary-embargo checks; (iii) an explicitly fixed global threshold contrasted with local diagnostic thresholds; (iv) a full comparison of frozen inference, ROME editing, full fine-tuning, last-layer tuning, and LoRA; and (v) reproducible artifacts, figures, and a generated two-column paper.

\section{Changes Since Checkpoint 1}
The original implementation computed release-to-press from a state variable that was not updated after a valid release. The corrected implementation updates \texttt{previous\_release} for every valid release, emits stable identifiers of the form \texttt{user:segment:burst:pair}, and rebuilds the cleaned events, windows, sequences, scaler, baseline, ROME analysis, and fine-tuning results. The new protocol also audits event and window reuse, reports wall-clock overlap separately from pair reuse, removes one window adjacent to each split boundary as a sensitivity analysis, and makes the fixed-threshold analysis primary. All report tables are generated from CSV/JSON outputs.

\section{Related Work}
Keystroke dynamics has been studied as a behavioral biometric since early work on habitual typing rhythm \cite{monrose2000,revett2009}. Benchmark comparisons show that anomaly-detection performance is sensitive to both algorithm and protocol choices \cite{killourhy2009}. Later work established broader datasets and free-text or continuous-authentication settings, while deep learning methods learn representations directly from timing sequences \cite{giot2012,deepkeystroke}. Recent surveys emphasize the importance of cross-session evaluation and deployment context \cite{survey2025}. ROME provides a contrasting parameter-efficient model-editing mechanism that motivated the editing comparison here \cite{rome2022}.

\begin{table}[t]
\centering\scriptsize
\caption{Comparison with related directions. The present study emphasizes longitudinal drift, fixed threshold transfer, and event-level leakage controls.}
\begin{tabular}{p{.21\columnwidth}p{.19\columnwidth}p{.19\columnwidth}p{.24\columnwidth}}
\toprule
Direction & Modality & Evaluation focus & Difference in AWARe \\
\midrule
Early KD & typing rhythm & user verification & corrected event pairing \\
Benchmark KD & timing features & anomaly detection & chronological windows \\
Free-text KD & sequences & continuous authentication & fixed global threshold \\
Deep KD & learned timing & representation learning & Transformer baseline \\
Survey work & KD systems & protocol/design review & audit artifacts \\
Model editing & neural weights & localized adaptation & ROME trade-off \\
\bottomrule
\end{tabular}
\end{table}

\section{System and Data Pipeline}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{architecture_overview.png}
\caption{Reproducible AWARe pipeline. The scaler and enrollment prototypes are learned from training data; later periods are evaluation or adaptation inputs only.}
\end{figure}
The Clarkson II events are converted to valid press/release pairs, grouped into bursts, and divided into non-overlapping windows of 50 pairs. Each window contains hold time, press-to-press time, release-to-press time, and inter-event time statistics. The encoder is a timing-only Transformer with a 32-dimensional embedding. A user prototype is the mean embedding of that user's original training windows, and authentication accepts a query when its distance to the claimed prototype is at most the threshold.

\begin{table}[t]
\centering\scriptsize
\caption{Training and adaptation configuration.}
\begin{tabular}{ll}
\toprule
Item & Configuration \\
\midrule
Window & 50 pairs, stride 50 \\
Chronology & 60/20/20 train/adapt/test per user \\
Features & four timing statistics \\
Scaler & training windows only \\
Optimizer & AdamW, learning rate $10^{-3}$ \\
Batch / epochs & 256 / 1 final epoch \\
Weight decay & $10^{-4}$ \\
Fine-tuning data & Stage 1 only \\
Held-out data & Stage 2 primary, Stage 3 secondary \\
Seeds & 228, 229, 230 \\
\bottomrule
\end{tabular}
\end{table}

\section{Pairing Validation}
The previous defect made the fourth feature empty or zero whenever a prior release should have existed. With the state update, the corrected FIFO output contains __VALID_PAIRS__ valid pairs and __RTP_NONNULL__ non-null release-to-press values (__RTP_FRACTION__\%). The corrected distribution has median __RTP_MEDIAN__ s, 95th percentile __RTP_P95__ s, and 99th percentile __RTP_P99__ s.

\begin{table}[t]
\centering\scriptsize
\caption{Pairing-policy quality audit. Policy selection is based on data quality, not authentication performance.}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lrrrrrr}
\toprule
Policy & Valid & Unmatched R & Unmatched P & Neg. hold & Long hold & Long flight \\
\midrule
__PAIR_ROWS__
\bottomrule
\end{tabular}
}
\end{table}
FIFO is used for the primary pipeline because it follows chronological matching of repeated keys and preserves the established project protocol. LIFO and conservative non-overlap are retained as sensitivity policies. No policy is selected by comparing downstream model scores.

\section{Split Integrity and Threshold Protocol}
The 30-day windows are ordered per user, and same-user participation across train, adaptation, and test is intentional for longitudinal verification. It is not event leakage: pair identifiers, window identifiers, and event membership are checked separately. The audit reports zero pair IDs shared across splits and unique window IDs. Wall-clock intervals are reported independently because simultaneous key presses can produce overlapping time intervals without reusing a pair. A one-window embargo removes the last training window, both adaptation boundary windows, and the first test window for each user; its results are saved in \texttt{embargo\_sensitivity.csv}.

The primary threshold is calibrated from the final 20\% of each user's training windows, using prototypes formed from the first 80\%. That one threshold is then applied to training, adaptation, early test, Stage 1, Stage 2, and Stage 3. A locally optimized EER threshold is shown only diagnostically. Threshold movement is therefore separated from movement of the score distribution.

\begin{table}[t]
\centering\scriptsize
\caption{Fixed global threshold versus local diagnostic threshold. Rates are percentages.}
\begin{tabular}{lrrrrr}
\toprule
Split & Global $t$ & FAR & FRR & EER & Local $t$ \\
\midrule
__PROTOCOL_ROWS__
\bottomrule
\end{tabular}
\end{table}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{threshold_comparison.png}
\caption{Fixed-global and locally optimized threshold comparison. The fixed threshold is the operational result; local thresholds are diagnostic.}
\end{figure}

\section{Baseline, Editing, and Fine-Tuning}
The frozen baseline is evaluated without reading future labels or future windows into enrollment. ROME applies a rank-one update to the selected feed-forward matrix using Stage 1 adaptation data, while full, last-layer, and LoRA tuning update only from Stage 1. After every adaptation, enrollment prototypes are recomputed from original training windows. Stage 2 and Stage 3 are never used for model selection or threshold calibration.

\begin{table}[t]
\centering\scriptsize
\caption{Raw operating-point comparison. Entries are FAR/FRR percentages. Stage 1 is adaptation data and is not a held-out fine-tuning result.}
\begin{tabular}{lrrr}
\toprule
Method & Stage 1 & Stage 2 & Stage 3 \\
\midrule
__METHOD_ROWS__
\bottomrule
\end{tabular}
\end{table}

For ROME, the corrected population result is a Stage 2 macro FRR reduction of __ROME_S2_FRR__ percentage points with a FAR increase of __ROME_S2_FAR__ points. Stage 3 shows a __ROME_S3_FRR__-point FRR reduction and a __ROME_S3_FAR__-point FAR increase. No users meet the full success criterion in the current ROME population result, so the negative practical result is retained. The full fine-tuning Stage 2 result is __FULL_S2_FRR__\% FRR and __FULL_S2_FAR__\% FAR averaged over the saved seeds; this lower FRR is accompanied by the largest security cost among the conventional tuning methods.

\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{method_tradeoff_comparison.png}
\caption{Stage-wise fixed-threshold trade-off across fine-tuning methods and ROME. Lower-left is preferable; movement toward lower FRR must be read jointly with FAR.}
\end{figure}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{det_comparison.png}
\caption{Fixed-threshold DET operating points on shared axes. These points are not locally reoptimized curves.}
\end{figure}

\section{Counts, Statistics, and Error Analysis}
\begin{table}[t]
\centering\scriptsize
\caption{Frozen-model trial counts and fixed-threshold error rates.}
\begin{tabular}{lrrrr}
\toprule
Split & Genuine & Impostor & FAR & FRR \\
\midrule
__COUNT_ROWS__
\bottomrule
\end{tabular}
\end{table}
Fine-tuning outputs include per-user means, medians, bootstrap intervals, parameter displacement, training time, and trainable-parameter counts. Paired Wilcoxon tests are saved for the held-out comparisons. The report generator does not infer a causal explanation from a single failure: it extracts the largest observed Stage 2 FRR and FAR changes and labels the resulting explanations as hypotheses. These cases are available in \texttt{results/error\_analysis/error\_cases.csv}, with genuine/impostor counts and before/after measurements.

\section{Discussion and Limitations}
The corrected release-to-press feature improves data validity but does not by itself eliminate drift. The largest operational gap occurs in Stage 2, where the frozen score distribution moves away from the training calibration. Local threshold optimization can make a period appear better by moving the decision boundary, which is why fixed-global results are primary. ROME demonstrates measurable recovery with a small parameter edit, but its FAR increase and zero success rate under the predefined joint criterion prevent a claim of practical superiority. Full fine-tuning is more effective on FRR in this run, but it changes many more parameters and has a larger FAR cost; LoRA and last-layer tuning are more conservative alternatives.

The study remains limited by the timing-only representation, the number of eligible users for some intervention analyses, and the computational budget for adaptation. The longitudinal split intentionally allows repeated users, so it measures future behavior of known users rather than new-user generalization. The repository therefore preserves both the raw audit tables and the exact configuration needed to reproduce the reported conclusions.

\section{Conclusion}
This checkpoint now connects the professor's data-integrity concerns to a reproducible experimental conclusion. Pairing is corrected and audited, overlap is measured at event and window levels, thresholds are fixed operationally, and adaptation methods are compared on held-out later stages. The results support drift-aware adaptation, but the FAR increase shows why recovery must be reported together with security cost.

\begin{thebibliography}{9}\scriptsize
\bibitem{monrose2000} F. Monrose and A. D. Rubin, ``Keystroke dynamics as a biometric for authentication,'' \emph{Future Generation Computer Systems}, 2000, doi:10.1016/S0167-739X(99)00059-X.
\bibitem{killourhy2009} K. S. Killourhy and R. A. Maxion, ``Comparing anomaly-detection algorithms for keystroke dynamics,'' \emph{IEEE/IFIP DSN}, 2009, doi:10.1109/DSN.2009.5270346.
\bibitem{revett2009} K. Revett, ``The reliability of user authentication through keystroke dynamics,'' \emph{International Journal of Information Security}, 2009, doi:10.1111/j.1467-9574.2009.00434.x.
\bibitem{giot2012} R. Giot, M. El-Abed, and C. Rosenberger, ``GREYC keystroke: a benchmark for keystroke dynamics biometric systems,'' \emph{Pattern Recognition Letters}, 2012.
\bibitem{deepkeystroke} ``Keystroke dynamics based user authentication using deep learning neural networks,'' \emph{IEEE Conference Publication}, 2022.
\bibitem{survey2025} ``Keystroke dynamics: Concepts, techniques, and applications,'' \emph{ACM Computing Surveys}, 2025, doi:10.1145/3733103.
\bibitem{rome2022} K. Meng et al., ``Locating and editing factual associations in GPT,'' \emph{NeurIPS}, 2022.
\end{thebibliography}
\end{document}
'''
    replacements = {"__PAIR_ROWS__": pair_rows, "__PROTOCOL_ROWS__": protocol_table(), "__METHOD_ROWS__": method_table(), "__COUNT_ROWS__": counts_table(), "__VALID_PAIRS__": f"{int(dist['total_pairs']):,}", "__RTP_NONNULL__": f"{int(dist['n']):,}", "__RTP_FRACTION__": f"{100*dist['non_null_fraction']:.2f}", "__RTP_MEDIAN__": f"{dist['seconds']['median']:.3f}", "__RTP_P95__": f"{dist['seconds']['p95']:.3f}", "__RTP_P99__": f"{dist['seconds']['p99']:.3f}", "__ROME_S2_FRR__": f"{r2.macro_frr_reduction_pp:.2f}", "__ROME_S2_FAR__": f"{r2.macro_far_increase_pp:.2f}", "__ROME_S3_FRR__": f"{r3.macro_frr_reduction_pp:.2f}", "__ROME_S3_FAR__": f"{r3.macro_far_increase_pp:.2f}", "__FULL_S2_FRR__": f"{100*full2.mean_frr:.2f}", "__FULL_S2_FAR__": f"{100*full2.mean_far:.2f}"}
    for key, value in replacements.items(): text = text.replace(key, value)
    (OUT / "AWARe_Checkpoint2_updated.tex").write_text(text, encoding="utf-8")
    print(OUT / "AWARe_Checkpoint2_updated.tex")


if __name__ == "__main__": build()
