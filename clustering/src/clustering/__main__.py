"""Command-line entry point: run the Lab 05 pipeline, write results, optionally build PDF/ZIP."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from clustering.cluster import (
    Partition,
    best,
    by_k,
    dbscan_sweep,
    eps_window,
    hierarchical_linkage,
    hierarchical_sweep,
    kmeans_sweep,
)
from clustering.compare import compare
from clustering.data import HANDLE, PROJECT_ROOT, load_dataset
from clustering.features import kmer_frequencies, write_features_csv
from clustering.plot import ABBR, draw_annotated_tree, draw_dendrogram, draw_pca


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
    """Create the clean Moodle archive ``clustering_<handle>.zip``."""
    root = Path(root).resolve()
    required = [
        root / name
        for name in ("README.txt", "notes.pdf", "pyproject.toml", ".python-version")
    ]
    for req in required:
        if not req.is_file():
            raise FileNotFoundError(f"Missing required submission file: {req}")
    dest = Path(out).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    top_files = [f for f in [*required, root / "uv.lock"] if f.is_file()]
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in top_files:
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


def _sil(p: Partition) -> str:
    return "-" if p.silhouette is None else f"{p.silhouette:.4f}"


def _members(ds, p: Partition) -> str:
    """Cluster members as ``Hsa+Ptr|Gga``; noise points go last as ``noise:Xtr``."""
    groups = {}
    for lab, a in zip(ds.labels, p.assign):
        groups.setdefault(a, []).append(ABBR[lab])
    ids = sorted(a for a in groups if a >= 0)
    parts = ["+".join(groups[a]) for a in ids]
    if -1 in groups:
        parts.append("noise:" + "+".join(groups[-1]))
    return "|".join(parts)


def _write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="clustering", description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    ap.add_argument(
        "--pdf",
        action="store_true",
        help="compile src/clustering/notes.tex to notes.pdf",
    )
    ap.add_argument("--zip", action="store_true", help=f"build clustering_{HANDLE}.zip")
    args = ap.parse_args(argv)
    out: Path = args.results_dir
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(
        PROJECT_ROOT / "data/tp53_cds.fasta",
        PROJECT_ROOT / "data/tree_paulhondola.nwk",
    )
    X = kmer_frequencies(ds.seqs)

    print(
        "GC% per species: "
        + ", ".join(
            f"{ABBR[lab]} {100 * (s.count('G') + s.count('C')) / len(s):.1f}"
            for lab, s in zip(ds.labels, ds.seqs)
        )
    )

    hier, km, db = hierarchical_sweep(X), kmeans_sweep(X), dbscan_sweep(X)
    bests = {"hier_best": best(hier), "kmeans_best": best(km), "dbscan_best": best(db)}
    named = {
        **bests,
        "hier_k3": by_k(hier, 3),
        "kmeans_k3": by_k(km, 3),
    }

    print("\nSilhouette (hierarchical average linkage / K-means), K=2..6")
    print(f"{'K':>3} {'hierarchical':>13} {'kmeans':>8}")
    for h, k in zip(hier, km):
        print(f"{h.k:>3} {_sil(h):>13} {_sil(k):>8}")
    multi = [p for p in db if p.n_clusters >= 2]
    print(
        f"\nDBSCAN settings with >=2 clusters ({len(multi)} of {len(db)}; "
        f"the other {len(db) - len(multi)} give 0 or 1 cluster, no Silhouette)"
    )
    print(f"{'param':<28} {'clusters':>8} {'noise':>5} {'Silhouette':>10}")
    for p in multi:
        print(f"{p.param:<28} {p.n_clusters:>8} {p.n_noise:>5} {_sil(p):>10}")

    print("\nChosen partitions")
    for name, p in named.items():
        if p is None:
            print(f"{name}: none (no DBSCAN setting reaches 2 clusters)")
            continue
        print(
            f"{name}: {p.param}, Silhouette {_sil(p)}, {p.n_clusters} clusters, "
            f"{p.n_noise} noise: {_members(ds, p)}"
        )
    if bests["dbscan_best"] is not None:
        lo, hi = eps_window(bests["dbscan_best"], X)
        hi_s = "inf" if hi is None else f"{hi:.4f}"
        print(
            f"DBSCAN best eps window: [{lo:.4f}, {hi_s}) at min_samples={bests['dbscan_best'].min_samples}"
        )

    comps = {
        n: compare(n, ds.labels, p, ds.tree) for n, p in named.items() if p is not None
    }
    print(
        "\nComparison with Lab 04 tree (ARI vs tree cut into the same number of clades)"
    )
    print(
        f"{'partition':<12} {'param':<28} {'K':>2} {'Silhouette':>10} {'ARI':>7} {'monophyletic':>12}"
    )
    comp_rows = []
    for n, c in comps.items():
        p = named[n]
        mono = f"{len(c.monophyletic)}/{len(c.monophyletic) + len(c.non_monophyletic)}"
        print(
            f"{n:<12} {p.param:<28} {c.n_clusters:>2} {_sil(p):>10} {c.ari:>7.4f} {mono:>12}"
        )
        comp_rows.append(
            [n, p.param, c.n_clusters, _sil(p), f"{c.ari:.4f}", mono, _members(ds, p)]
        )

    sfx = f"_{HANDLE}"
    write_features_csv(ds.labels, X, out / f"kmer_freqs{sfx}.csv")
    _write_csv(
        out / f"silhouette{sfx}.csv",
        ["method", "param", "n_clusters", "n_noise", "silhouette"],
        [
            [p.method, p.param, p.n_clusters, p.n_noise, _sil(p)]
            for p in [*hier, *km, *db]
        ],
    )
    _write_csv(
        out / f"clusters{sfx}.csv",
        ["label", "group", *named],
        [
            [lab, g, *("" if p is None else p.assign[i] for p in named.values())]
            for i, (lab, g) in enumerate(zip(ds.labels, ds.groups))
        ],
    )
    _write_csv(
        out / f"comparison{sfx}.csv",
        [
            "partition",
            "param",
            "n_clusters",
            "silhouette",
            "ari_vs_tree",
            "monophyletic",
            "clusters",
        ],
        comp_rows,
    )

    draw_dendrogram(ds, hierarchical_linkage(X), out / f"dendrogram{sfx}.png")
    draw_pca(
        ds,
        X,
        [
            ("Hierarchical (best)", named["hier_best"]),
            ("K-means (best)", named["kmeans_best"]),
            ("DBSCAN (best)", named["dbscan_best"]),
            ("Hierarchical K=3", named["hier_k3"]),
            ("K-means K=3", named["kmeans_k3"]),
        ],
        out / f"pca{sfx}.png",
    )
    heads = {
        "hier_best": "H*",
        "kmeans_best": "KM*",
        "dbscan_best": "DB*",
        "hier_k3": "H3",
        "kmeans_k3": "KM3",
    }
    draw_annotated_tree(
        ds,
        [(heads[n], p) for n, p in named.items() if p is not None],
        out / f"tree_clusters{sfx}.png",
    )
    print(f"\nWrote results to {out}")

    if args.pdf:
        print(
            f"Wrote {compile_notes_pdf(PROJECT_ROOT / 'src/clustering/notes.tex', PROJECT_ROOT / 'notes.pdf')}"
        )
    if args.zip:
        print(
            f"Wrote {build_submission_zip(PROJECT_ROOT, PROJECT_ROOT / f'clustering_{HANDLE}.zip')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
