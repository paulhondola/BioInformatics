"""Command-line entry point: run the Lab 08 pipeline, write results, optionally build PDF/ZIP."""

from __future__ import annotations

import argparse
import csv
import shutil
import statistics
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from machine_learning.data import (
    HANDLE,
    PROJECT_ROOT,
    RANDOM_STATE,
    load_dataset,
    split,
)
from machine_learning.models import (
    HIDDEN_FRACTIONS,
    evaluate,
    gene_importance,
    logistic_regression,
    pseudo_label,
    random_forest,
    repeated_splits,
)
from machine_learning.plot import (
    SHORT,
    draw_confusions,
    draw_low_variance,
    draw_scatter,
)
from machine_learning.unsupervised import cluster, crosstab, drop_low_variance, project

REPORT = f"report_lab08_{HANDLE}.pdf"


def _find_pdflatex() -> str:
    found = shutil.which("pdflatex")
    if found:
        return found
    mac_tex = Path("/Library/TeX/texbin/pdflatex")
    if mac_tex.is_file():
        return str(mac_tex)
    raise RuntimeError("pdflatex not found on PATH or /Library/TeX/texbin/pdflatex")


def compile_notes_pdf(tex: Path, out: Path) -> Path:
    """Compile ``tex`` with pdflatex in a temporary directory (run from tex's folder for \\includegraphics)."""
    src = Path(tex).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"LaTeX source not found: {src}")
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [
                _find_pdflatex(),
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-output-directory={tmp}",
                str(src),
            ],
            cwd=src.parent,
            capture_output=True,
            text=True,
            errors="replace",  # pdflatex logs are not always valid UTF-8
            check=False,
        )
        built = Path(tmp) / f"{src.stem}.pdf"
        if proc.returncode != 0 or not built.is_file():
            raise RuntimeError(
                f"pdflatex failed (code {proc.returncode}):\n{proc.stdout[-800:]}"
            )
        dest = Path(out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, dest)
    return dest


def build_submission_zip(root: Path, out: Path) -> Path:
    """Create the clean Moodle archive ``machine_learning_<handle>.zip``."""
    root = Path(root).resolve()
    required = [
        root / name
        for name in (
            "README.txt",
            REPORT,
            "pyproject.toml",
            ".python-version",
            "uv.lock",
        )
    ]
    for req in required:
        if not req.is_file():
            raise FileNotFoundError(f"Missing required submission file: {req}")
    dest = Path(out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in required:
            zf.write(f, arcname=f.relative_to(root).as_posix())
        for d in ("data", "results", "src", "tests"):
            for item in sorted((root / d).rglob("*")):
                if (
                    item.is_dir()
                    or "__pycache__" in item.parts
                    or item.name == ".DS_Store"
                    or item.suffix in {".pyc", ".pyo"}
                ):
                    continue
                zf.write(item, arcname=item.relative_to(root).as_posix())
    return dest


def summary(rows: list[dict], key: str) -> tuple[float, float, float, float]:
    """Mean, sample SD, minimum and maximum of one column."""
    v = [r[key] for r in rows]
    return statistics.fmean(v), statistics.stdev(v), min(v), max(v)


def wins(rows: list[dict], a: str, b: str) -> int:
    """Number of splits in which ``a`` is strictly better than ``b``."""
    return sum(r[a] > r[b] for r in rows)


def _write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="machine-learning", description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    ap.add_argument("--pdf", action="store_true", help=f"compile notes.tex to {REPORT}")
    ap.add_argument(
        "--zip", action="store_true", help=f"build machine_learning_{HANDLE}.zip"
    )
    args = ap.parse_args(argv)
    out: Path = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_{HANDLE}"

    log: list[str] = []

    def say(text: str) -> None:
        print(text)
        log.append(text)

    ds = load_dataset()
    train, test = split(ds.y)
    say(
        f"{len(ds.y)} samples x {len(ds.genes)} genes, {len(ds.classes)} tissues; "
        f"{len(train)} train / {len(test)} test"
    )

    rf = evaluate(random_forest(RANDOM_STATE), ds, train, test)
    lr = evaluate(logistic_regression(), ds, train, test)
    report = "\n".join(
        f"=== {name} ===\n{ev.report}"
        for name, ev in (("Random Forest", rf), ("Logistic Regression", lr))
    )
    say(f"\n{report}\nMacro-F1: RF {rf.macro_f1:.3f}, LogReg {lr.macro_f1:.3f}")
    (out / f"classification_report{sfx}.txt").write_text(report, encoding="utf-8")
    draw_confusions(rf, lr, ds.classes, out / f"confusion_rf{sfx}.png")

    importance = gene_importance(rf.model, ds.genes)
    _write_csv(
        out / f"feature_importance{sfx}.csv",
        ["Gene", "Importance"],
        [[g, f"{v:.6f}"] for g, v in importance],
    )
    say("\nTop 10 genes: " + ", ".join(f"{g} {v:.3f}" for g, v in importance[:10]))

    say("Median TPM of the top 5 genes and of SFN (an epithelial gene):")
    say(f"{'':<9}" + "".join(f"{SHORT[c]:>14}" for c in ds.classes))
    for gene in [*(g for g, _ in importance[:5]), "SFN"]:
        tpm = 2 ** ds.X[:, ds.genes.index(gene)] - 1
        medians = [np.median(tpm[ds.labels == c]) for c in ds.classes]
        say(f"{gene:<9}" + "".join(f"{m:>14.1f}" for m in medians))

    before = project(ds.X, ds.y)
    clusterings = cluster(ds.X, ds.y)
    header, table = crosstab(ds.labels, clusterings)
    _write_csv(out / f"cluster_crosstab{sfx}.csv", header, table)
    draw_scatter(before, ds.labels, clusterings, out / f"sup_vs_unsup_scatter{sfx}.png")
    say("\nKMeans on z-scored genes")
    for c in clusterings:
        say(f"K={c.k}: Silhouette {c.silhouette:.3f}, ARI vs tissue {c.ari:.3f}")
    for row in [header, *table]:
        say(f"{row[0]:<31}" + "".join(f"{v:>7}" for v in row[1:]))

    # K=3 splits the stomach samples; describe the ones that share the liver's cluster
    k3 = clusterings[1].assign
    with_liver = k3 == np.bincount(k3[ds.labels == "Liver"]).argmax()
    stomach = ds.labels == "Stomach"
    lower = ds.X[stomach & with_liver].mean(0) < ds.X[stomach & ~with_liver].mean(0)
    say(
        f"{(stomach & with_liver).sum()} stomach samples share the liver's K=3 cluster; "
        f"their mean is below the other stomach samples in {lower.sum()} of {len(lower)} genes"
    )
    liver = ds.X[ds.labels == "Liver"].mean(0) < ds.X[stomach].mean(0)
    say(f"Liver mean is below the stomach mean in {liver.sum()} of {len(liver)} genes")

    X_less, _, dropped = drop_low_variance(ds.X, ds.genes)
    after = project(X_less, ds.y)
    draw_low_variance(before, after, ds.labels, out / f"pca_low_variance{sfx}.png")
    say(f"\nDropped low-variance genes: {', '.join(dropped)}")
    for name, p in (("before", before), ("after", after)):
        say(
            f"PCA {name}: PC1 {100 * p.explained[0]:.1f}%, PC2 {100 * p.explained[1]:.1f}%, "
            f"tissue Silhouette in the plane {p.tissue_silhouette:.3f}"
        )

    say("\nPseudo-labels on the fixed split (macro-F1)")
    for fraction in HIDDEN_FRACTIONS:
        r = pseudo_label(ds, train, test, fraction, RANDOM_STATE)
        say(
            f"{fraction:.0%} hidden: {r.n_labelled} labelled only {r.baseline_f1:.3f}, "
            f"with {r.n_hidden} pseudo-labels {r.pseudo_f1:.3f} "
            f"({r.pseudo_accuracy:.1%} of them correct), all true labels {rf.macro_f1:.3f}"
        )

    rows = repeated_splits(ds)
    _write_csv(
        out / f"repeated_splits{sfx}.csv",
        list(rows[0]),
        [[r["seed"], *(f"{v:.6f}" for v in list(r.values())[1:])] for r in rows],
    )
    say(f"\n{len(rows)} random splits: mean (SD) min-max")
    for key in list(rows[0])[1:]:
        mean, sd, lo, hi = summary(rows, key)
        say(f"{key:<10} {mean:.3f} ({sd:.3f}) {lo:.3f}-{hi:.3f}")
    for a, b in (
        ("logreg", "rf"),
        ("pseudo_30", "base_30"),
        ("pseudo_50", "base_50"),
    ):
        gain = [{"d": r[a] - r[b]} for r in rows]
        mean, _, lo, hi = summary(gain, "d")
        say(
            f"{a} vs {b}: better in {wins(rows, a, b)}, worse in {wins(rows, b, a)}; "
            f"difference {mean:+.3f} ({lo:+.3f} to {hi:+.3f})"
        )
    text = "\n".join(log) + "\n"
    (out / f"pipeline_output{sfx}.txt").write_text(text, encoding="utf-8")
    print(f"\nWrote results to {out}")

    if args.pdf:
        tex = PROJECT_ROOT / "src/machine_learning/notes.tex"
        print(f"Wrote {compile_notes_pdf(tex, PROJECT_ROOT / REPORT)}")
    if args.zip:
        dest = PROJECT_ROOT / f"machine_learning_{HANDLE}.zip"
        print(f"Wrote {build_submission_zip(PROJECT_ROOT, dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
