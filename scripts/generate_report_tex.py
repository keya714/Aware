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
        for period in ["stage_2", "stage_3"]:
            x = d[d.period == period].iloc[0]
            rows.append(f"{labels[method]} & {period.replace('_', ' ').title()} & {pct(x.mean_far)} / {pct(x.mean_frr)}\\\\")
    for _, x in rome.iterrows():
        label = "Early test" if x.period == "early_test" else x.period.replace('_', ' ').title()
        rows.append(f"ROME & {label} & {pct(x.macro_after_far)} / {pct(x.macro_after_frr)}\\\\")
    return "\n".join(rows)


def rome_matched_table():
    protocol = pd.read_csv(R / "protocol_audit/threshold_comparison.csv")
    pooled = protocol[(protocol.period == "stage_2") & (protocol.threshold_mode == "global_fixed")].iloc[0]
    rome = pd.read_csv(R / "model_editing/rome_population_summary.csv")
    matched = rome[rome.period == "stage_2"].iloc[0]
    return "\n".join([
        f"Frozen baseline (all pooled trials) & {pct(pooled.far)} & {pct(pooled.frr)}\\\\",
        f"Frozen baseline (ROME-eligible, 33-user macro) & {pct(matched.macro_before_far)} & {pct(matched.macro_before_frr)}\\\\",
        f"ROME after edit (same 33-user macro) & {pct(matched.macro_after_far)} & {pct(matched.macro_after_frr)}\\\\",
    ])


def stage_table():
    d = pd.read_csv(R / "remaining_stage_metadata.csv")
    roles = {
        "stage_1": "First later interval; adaptation and drift ranking",
        "stage_2": "Second later interval; primary held-out evaluation",
        "stage_3": "Third later interval; secondary held-out evaluation",
    }
    rows = []
    for stage in ["stage_1", "stage_2", "stage_3"]:
        g = d[d.stage == stage]
        rows.append(f"{stage.replace('_', ' ').title()} & {roles[stage]} & {len(g):,} & {g.user_id.astype(str).nunique()}\\\\")
    return "\n".join(rows)


def counts_table():
    d = pd.read_csv(R / "protocol_audit/threshold_comparison.csv")
    rows = []
    for period in ["train", "adapt", "test", "stage_1", "stage_2", "stage_3"]:
        x = d[(d.period == period) & (d.threshold_mode == "global_fixed")].iloc[0]
        rows.append(f"{period.replace('_',' ').title()} & {int(x.genuine_trials):,} & {int(x.impostor_trials):,} & {pct(x.far)} & {pct(x.frr)}\\\\")
    return "\n".join(rows)


def error_case_table():
    d = pd.read_csv(R / "error_analysis/error_cases.csv")
    rows = []
    for _, x in d.head(3).iterrows():
        rows.append(
            f"{int(x.user_id)} & {str(x.method).replace('_', ' ')} & {x.failure_type.replace('_', ' ')} & "
            f"{int(x.genuine_windows)} & {int(x.impostor_windows):,} & "
            f"{100*float(x.frr):.1f} / {100*float(x.far):.1f}\\\\"
        )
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
\usepackage{times,microtype,booktabs,graphicx,amsmath,amssymb,array,url,xcolor,caption}
\usepackage[hidelinks]{hyperref}
\graphicspath{{../../clarkson2_30day_model/figures/}{../../clarkson2_30day_model/results/figures/}{../../clarkson2_30day_model/results/model_editing/figures/}{../../clarkson2_30day_model/results/protocol_audit/}}
\setlength{\parindent}{1em}\setlength{\parskip}{3pt}
\title{\textbf{AWARe: Longitudinal Drift and Model Adaptation for Biometric Authentication}}
\author{Biometric Term Project}
\date{November 2026}
\begin{document}
\maketitle
\begin{abstract}
Longitudinal behavioral biometric authentication must remain reliable as a user's typing behavior changes over time. We present AWARe, a timing-based keystroke-authentication pipeline that combines corrected press/release pairing, chronological 50-pair windows, a Transformer encoder, and a fixed global decision threshold transferred across later periods. The evaluation separates enrollment, adaptation, and held-out longitudinal stages while auditing event reuse, split integrity, and pairing quality. On the frozen model, false rejection rises from 14.86\% in the early held-out test period to 53.40\% in Stage 2, demonstrating substantial behavioral drift. Parameter-efficient ROME editing reduces matched-population Stage 2 false rejection from 51.36\% to 34.86\%, but increases false acceptance from 11.72\% to 16.64\%. Full fine-tuning achieves a lower Stage 2 false-rejection rate of 33.81\%, accompanied by a larger false-acceptance rate of 23.01\%. These results show that longitudinal adaptation can recover genuine-user continuity, but improvements must be reported together with their impostor-acceptance cost under a fixed operational threshold.
\end{abstract}
\noindent\textbf{Keywords:} keystroke dynamics, behavioral biometrics, concept drift, Transformer, model editing, fine-tuning

\section{Introduction}
Keystroke dynamics offers passive and inexpensive behavioral authentication, but a user's typing behavior is not stationary. Fatigue, device context, task, and time can move the genuine score distribution away from the enrollment distribution. A useful longitudinal study therefore needs three properties: a trustworthy event-to-feature pipeline, a chronological evaluation that prevents event reuse, and an operational decision threshold that is not reoptimized after observing each future period.

This report responds directly to the Checkpoint 1 feedback. The contributions are: (i) a corrected release-to-press feature and policy audit; (ii) event, pair, window, chronology, and boundary-embargo checks; (iii) an explicitly fixed global threshold contrasted with local diagnostic thresholds; and (iv) a full comparison of frozen inference, ROME editing, full fine-tuning, last-layer tuning, and LoRA.

\section{Changes Since Checkpoint 1}
The original implementation computed release-to-press from a state variable that was not updated after a valid release. The corrected implementation updates \texttt{previous\_release} for every valid release, emits stable identifiers of the form \texttt{user:segment:burst:pair}, and rebuilds the cleaned events, windows, sequences, scaler, baseline, ROME analysis, and fine-tuning results. The new protocol also audits event and window reuse, reports wall-clock overlap separately from pair reuse, removes one window adjacent to each split boundary as a sensitivity analysis, and makes the fixed-threshold analysis primary.

\section{Related Work}
Keystroke dynamics has been studied as a behavioral biometric since early work on habitual typing rhythm \cite{monrose2000,revett2009}. These studies established that timing patterns can distinguish users, but their evaluation settings generally emphasize verification performance under a relatively short or fixed collection protocol. Benchmark comparisons show that anomaly-detection performance is sensitive to both algorithm and protocol choices \cite{killourhy2009}; this motivates treating data construction, chronology, and threshold selection as part of the experiment rather than as implementation details.

Later work introduced broader datasets and free-text or continuous-authentication settings, while deep-learning methods learned representations directly from timing sequences \cite{giot2012,deepkeystroke}. These directions support learned embeddings and passive monitoring, but they do not by themselves establish how a threshold calibrated at enrollment behaves after a user's typing distribution changes. Recent survey work likewise emphasizes cross-session evaluation and deployment context \cite{survey2025}. ROME provides a contrasting parameter-efficient model-editing mechanism that motivates the adaptation comparison here \cite{rome2022}: it offers a localized update, but its security effect must be measured alongside any recovery of genuine-user performance.

Unlike prior studies that optimize or report thresholds independently for each evaluation set, AWARe calibrates the operational threshold on the training period and transfers it unchanged across later longitudinal stages. This isolates score-distribution drift from threshold reoptimization. AWARe also combines corrected event-level pairing, chronological windows, split-integrity audits, and separate FAR/FRR reporting, making the research gap operational: the question is not only whether a model authenticates users, but whether its decision rule remains reliable as known users' behavior evolves.

\begin{table}[t]
\centering\scriptsize
\caption{Comparison with related directions. KD denotes keystroke dynamics. The present study emphasizes longitudinal drift, fixed threshold transfer, and event-level leakage controls.}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{p{.18\columnwidth}p{.22\columnwidth}p{.24\columnwidth}p{.25\columnwidth}}
\toprule
Direction & What prior work studies & Limitation for deployment & AWARe comparison \\
\midrule
Early KD & typing rhythm and verification & often short or fixed collection settings & corrected pairing and longitudinal transfer \\
Benchmark KD & timing features and anomaly detection & performance depends on protocol choices & chronological windows and split audits \\
Free-text KD & sequence-based continuous authentication & threshold behavior under drift is not isolated & fixed global threshold \\
Deep KD & learned timing representations & learned embeddings do not ensure future calibration & Transformer baseline with frozen enrollment \\
Survey work & KD systems and deployment design & identifies cross-session concerns but does not test this pipeline & reproducible audit artifacts \\
Model editing & localized neural adaptation & recovery can trade against impostor rejection & ROME FAR/FRR trade-off \\
\bottomrule
\end{tabular}
}
\end{table}

\section{System and Data Pipeline}
\begin{figure}[t]
\centering\includegraphics[width=\columnwidth]{architecture_overview.png}
\caption{Reproducible AWARe pipeline. The scaler and enrollment prototypes are learned from training data; later periods are evaluation or adaptation inputs only.}
\end{figure}
The Clarkson II events are converted to valid press/release pairs, grouped into bursts, and divided into non-overlapping windows of 50 pairs. Each window contains hold time, press-to-press time, release-to-press time, and inter-event time statistics. The encoder is a timing-only Transformer with a 32-dimensional embedding. A user prototype is the mean embedding of that user's original training windows, and authentication accepts a query when its distance to the claimed prototype is at most the threshold.

The first-30-day capped dataset retains each user's events from that user's first timestamp through the first 30 calendar days. Windows are ordered chronologically per user and divided into 60\% training, 20\% adaptation/calibration, and 20\% first-30-day test data. After day 30, each user's remaining timestamps are divided into three equal chronological intervals. These user-specific relative stages are not fixed global periods such as days 30--60, 60--90, and 90--120; their durations differ because users have different amounts of remaining activity.

\begin{table}[t]
\centering\scriptsize
\caption{Longitudinal stages constructed from post-30-day activity. Counts are generated from the current stage metadata.}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{p{.16\columnwidth}p{.48\columnwidth}rr}
\toprule
Stage & Role & Windows & Users \\
\midrule
__STAGE_ROWS__
\bottomrule
\end{tabular}
}
\end{table}

Stage 1 is the adaptation and drift-ranking interval. ROME uses Stage 1 to construct a rank-one edit to the second Transformer layer's feed-forward projection. Full fine-tuning, last-layer tuning, and LoRA also use Stage 1 as their adaptation data. Stage 2 is the primary held-out evaluation interval, and Stage 3 is the secondary held-out evaluation interval. After adaptation, enrollment prototypes are still computed from the original first-30-day training windows.

For a window $X$, the encoder produces a compact representation
\begin{equation}
z=f_\theta(X),
\end{equation}
where $f_\theta$ is the trained Transformer and $z\in\mathbb{R}^{32}$. For user $u$, the enrollment prototype is the mean of the embeddings from that user's enrollment windows:
\begin{equation}
p_u=\frac{1}{N_u}\sum_{i=1}^{N_u}f_\theta(X_i^u).
\end{equation}
The verification score is the Euclidean distance to the claimed user's prototype,
\begin{equation}
d(X,u)=\lVert f_\theta(X)-p_u\rVert_2.
\end{equation}
The system accepts a query only when the distance is no greater than the threshold:
\begin{equation}
\operatorname{Accept}(X,u)=
\begin{cases}
1,&d(X,u)\leq\tau_{\text{train}},\\
0,&d(X,u)>\tau_{\text{train}}.
\end{cases}
\end{equation}
Here $\tau_{\text{train}}$ is calibrated from the training-period calibration windows after the prototypes are formed. The same value is applied to adaptation, early test, Stage 1, Stage 2, and Stage 3; later periods cannot change the operational decision boundary.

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
\caption{Pairing-policy quality audit. Long-hold and long-flight counts are rejected-pair counts and are not included in valid-pair totals or downstream feature extraction.}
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
The audit counts distinguish valid rows from rejected candidate pairs. In the pairing implementation, a matched pair with hold time greater than 5 seconds, flight time greater than 60 seconds, or a negative hold is counted for auditing and discarded before a clean-event row is written. Thus FIFO's 4,926,669 long holds are not accepted as unusually long biometric observations: they do not enter feature extraction, 50-pair windows, scaling, training, or authentication. Only the 5,446,492 valid FIFO pairs continue into the primary experiment.

FIFO is used for the primary pipeline because it matches the oldest outstanding press for a repeated key, follows the predefined chronological project protocol, and keeps policy selection independent of downstream model scores. LIFO matches the newest outstanding press and therefore produces a different quality profile, while conservative non-overlap rejects overlapping presses. Both are retained as sensitivity policies rather than alternative primary datasets.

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

\section{Evaluation Metrics and Protocol Interpretation}
For each evaluation period, genuine trials pair a query window with the prototype of its true user, while impostor trials pair the same query with a different enrolled user's prototype. With $\tau_{\text{train}}$ fixed, the false-rejection rate is
\begin{equation}
\operatorname{FRR}=\frac{\#\{\text{genuine }d>\tau_{\text{train}}\}}{\#\{\text{genuine trials}\}},
\end{equation}
and the false-acceptance rate is
\begin{equation}
\operatorname{FAR}=\frac{\#\{\text{impostor }d\leq\tau_{\text{train}}\}}{\#\{\text{impostor trials}\}}.
\end{equation}
The report also records a locally optimized equal-error-rate threshold, but that value is diagnostic only. It answers the question of where a particular period's genuine and impostor score distributions would intersect after re-calibration; it does not represent the deployed system's decision rule. The fixed-threshold table therefore provides the primary longitudinal result, while the local threshold column shows how much apparent improvement could be obtained simply by moving the boundary.

This distinction is important for interpreting adaptation. A method that reduces FRR while substantially increasing FAR may restore continuity for genuine users by making the representation less conservative, but it may also reduce separation from impostors. Conversely, a stable FAR with rising FRR indicates that the enrollment representation is becoming less compatible with the user's later behavior without necessarily making impostor queries more similar. Reporting both rates at shared thresholds preserves this security-versus-usability trade-off across frozen inference, ROME, and fine-tuning.

The chronological protocol treats the first 30 days as the enrollment and calibration period, uses later data for adaptation only when a method explicitly permits it, and reserves Stages 2 and 3 for held-out evaluation. Same-user membership across periods is intentional because the study measures longitudinal authentication of known users. Pair identifiers, window identifiers, and event membership are audited separately so that a repeated user is not confused with reused evidence. The one-window embargo is reported as a sensitivity analysis around each boundary.

\section{Baseline, Editing, and Fine-Tuning}
The frozen baseline is evaluated without reading future labels or future windows into enrollment. ROME applies a rank-one update to the selected feed-forward matrix using Stage 1 adaptation data, while full, last-layer, and LoRA tuning update only from Stage 1. After every adaptation, enrollment prototypes are recomputed from original training windows. Stage 2 and Stage 3 are never used for model selection or threshold calibration.

The ROME baseline must be compared within its eligible population. Table~\ref{tab:romematched} reports the broad pooled frozen result alongside the matched 33-user macro-average used by the ROME analysis. The 9.44\% pooled FAR and the 11.72\% macro FAR are not contradictory measurements; they weight different users and trials. The apples-to-apples ROME comparison is the change from 11.72\% to 16.64\% macro FAR and from 51.36\% to 34.86\% macro FRR on the same eligible users.

\begin{table}[t]
\centering\scriptsize
\caption{Stage 2 ROME comparison with aggregation and population made explicit. Rates are percentages.}
\label{tab:romematched}
\begin{tabular}{p{.62\columnwidth}rr}
\toprule
Population and aggregation & FAR & FRR \\
\midrule
__ROME_MATCHED_ROWS__
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering\scriptsize
\caption{Method-specific operating-point comparison. Entries are FAR/FRR percentages. Stage 1 is the fine-tuning adaptation source and is not shown as a held-out result; ROME's early-test row is labeled separately.}
\begin{tabular}{lll}
\toprule
Method & Evaluation period & FAR / FRR \\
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
\caption{Fixed-threshold DET operating points on shared axes. Each method has three dots, representing Early Test, Stage 2, and Stage 3 in chronological order; the connected segments show movement between those periods. These points are not locally reoptimized curves.}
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

The frozen model's FRR rises from 14.86\% on the first held-out test period to 43.64\% in Stage 1, 53.40\% in Stage 2, and 44.05\% in Stage 3, while FAR rises more modestly from 6.99\% to 9.44\% in Stage 2. This pattern is consistent with a larger shift in genuine-user distances than in impostor distances. The user-level drift audit measures the increase relative to each user's first-30-day test distance; it identifies 74 ranked users, with user 163748 having the largest mean absolute drift of 0.6875 and a maximum relative drift of 1.9013. These are measured score and embedding changes, not causal explanations.

Table~\ref{tab:errorcases} summarizes the three saved representative cases. The first two contain only one genuine window, so their 100\% FRR should be interpreted together with the small genuine sample rather than as a population estimate. The ROME case illustrates the opposite security trade-off: reduced genuine rejection can coexist with a larger impostor acceptance rate. The hypotheses in the source artifact therefore require score-distribution inspection or additional controlled data before being treated as explanations.

\begin{table}[t]
\centering\scriptsize
\caption{Representative Stage 2 error cases selected from the saved error-analysis artifact. Rates are FRR/FAR percentages.}
\label{tab:errorcases}
\resizebox{\columnwidth}{!}{%
\begin{tabular}{l l p{.24\columnwidth} r r c}
\toprule
User & Method & Failure type & Genuine & Impostor & FRR/FAR \\
\midrule
__ERROR_CASE_ROWS__
\bottomrule
\end{tabular}
}
\end{table}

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
\bibitem{deepkeystroke} Y. B. W. Piugie, J. Di Manno, C. Rosenberger, and C. Charrier, ``Keystroke dynamics based user authentication using deep learning neural networks,'' in \emph{2022 International Conference on Cyberworlds (CW)}, pp. 220--227, 2022, doi:10.1109/CW55638.2022.00052.
\bibitem{survey2025} R. Shadman, A. A. Wahab, M. Manno, M. Lukaszewski, D. Hou, and F. Hussain, ``Keystroke dynamics: Concepts, techniques, and applications,'' \emph{ACM Computing Surveys}, vol. 57, no. 11, Art. 283, pp. 1--35, 2025, doi:10.1145/3733103.
\bibitem{rome2022} K. Meng et al., ``Locating and editing factual associations in GPT,'' \emph{NeurIPS}, 2022.
\end{thebibliography}
\end{document}
'''
    replacements = {"__PAIR_ROWS__": pair_rows, "__PROTOCOL_ROWS__": protocol_table(), "__METHOD_ROWS__": method_table(), "__ROME_MATCHED_ROWS__": rome_matched_table(), "__STAGE_ROWS__": stage_table(), "__COUNT_ROWS__": counts_table(), "__ERROR_CASE_ROWS__": error_case_table(), "__VALID_PAIRS__": f"{int(dist['total_pairs']):,}", "__RTP_NONNULL__": f"{int(dist['n']):,}", "__RTP_FRACTION__": f"{100*dist['non_null_fraction']:.2f}", "__RTP_MEDIAN__": f"{dist['seconds']['median']:.3f}", "__RTP_P95__": f"{dist['seconds']['p95']:.3f}", "__RTP_P99__": f"{dist['seconds']['p99']:.3f}", "__ROME_S2_FRR__": f"{r2.macro_frr_reduction_pp:.2f}", "__ROME_S2_FAR__": f"{r2.macro_far_increase_pp:.2f}", "__ROME_S3_FRR__": f"{r3.macro_frr_reduction_pp:.2f}", "__ROME_S3_FAR__": f"{r3.macro_far_increase_pp:.2f}", "__FULL_S2_FRR__": f"{100*full2.mean_frr:.2f}", "__FULL_S2_FAR__": f"{100*full2.mean_far:.2f}"}
    for key, value in replacements.items(): text = text.replace(key, value)
    (OUT / "AWARe_Checkpoint2_updated.tex").write_text(text, encoding="utf-8")
    print(OUT / "AWARe_Checkpoint2_updated.tex")


if __name__ == "__main__": build()
