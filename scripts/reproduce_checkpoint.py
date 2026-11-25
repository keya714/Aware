"""Reproduce the checkpoint audit, experiments, figures, and paper build.

The expensive model stages are intentionally explicit. Use --skip-experiments
when only regenerating report artifacts from existing checkpoints.
"""
from pathlib import Path
import argparse, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-experiments", action="store_true"); ap.add_argument("--epochs", type=int, default=1); args = ap.parse_args()
    run([PY, "-m", "pytest", "-q"])
    if not args.skip_experiments:
        run([PY, "clarkson2_preprocessing/rebuild_clean_dataset.py", "--policy", "fifo"])
        run([PY, "clarkson2_30day_model/build_30day_dataset.py"])
        run([PY, "clarkson2_attention_model/prepare_sequences.py"])
        run([PY, "clarkson2_attention_model/train_attention.py"])
        run([PY, "clarkson2_30day_model/fine_tuning.py", "--epochs", str(args.epochs), "--seeds", "228", "229", "230"])
        run([PY, "clarkson2_30day_model/model_editing.py"])
    run([PY, "scripts/generate_checkpoint_artifacts.py"])
    run([PY, "scripts/generate_report_tex.py"])
    tex = ROOT / "output/latex/AWARe_Checkpoint2_updated.tex"; pdf = ROOT / "output/pdf"; pdf.mkdir(parents=True, exist_ok=True)
    run(["tectonic", "--outdir", str(pdf), str(tex)])
    print("Checkpoint artifacts and PDF regenerated.")


if __name__ == "__main__": main()
