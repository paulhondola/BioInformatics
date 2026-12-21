"""Command-line entry point: run the Lab 09 pipeline, write results, optionally build PDF/ZIP."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from drug_repurposing.data import (
    DATA,
    HANDLE,
    PROJECT_ROOT,
    load_disease_genes,
    load_drug_gene,
    load_known,
    load_pathways,
    load_ppi,
)
from drug_repurposing.network import (
    add_ppi,
    build_bipartite,
    similarity_edges,
    similarity_graph,
    summarize_drugs,
)
from drug_repurposing.plot import draw_network
from drug_repurposing.proximity import compare_rankings, proximity_ranking, rwr_ranking

DISEASE = "D03"
TOP = 5
REPORT_NAME = f"report_repurposing_{HANDLE}.pdf"


def _find_pdflatex() -> str:
    found = shutil.which("pdflatex")
    if found:
        return found
    mac_tex = Path("/Library/TeX/texbin/pdflatex")
    if mac_tex.is_file():
        return str(mac_tex)
    raise RuntimeError("pdflatex not found on PATH or /Library/TeX/texbin/pdflatex")


def compile_report_pdf(tex: Path, out: Path) -> Path:
    """Compile ``tex`` with pdflatex in a temporary directory (run from tex's folder for includes)."""
    src = Path(tex).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"LaTeX source not found: {src}")
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.run(
            [_find_pdflatex(), "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}", str(src)],
            cwd=src.parent, capture_output=True, text=True, errors="replace", check=False,
        )  # fmt: skip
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
    """Create the clean Moodle archive ``drug_repurposing_<handle>.zip``."""
    root = Path(root).resolve()
    required = [
        root / n
        for n in ("README.txt", REPORT_NAME, "pyproject.toml", ".python-version")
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


def _write_csv(path: Path, header: list[str], rows) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="drug-repurposing", description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    ap.add_argument(
        "--pdf",
        action="store_true",
        help=f"compile src/drug_repurposing/report.tex to {REPORT_NAME}",
    )
    ap.add_argument(
        "--zip", action="store_true", help=f"build drug_repurposing_{HANDLE}.zip"
    )
    args = ap.parse_args(argv)
    default_results = (PROJECT_ROOT / "results").resolve()
    if (args.pdf or args.zip) and args.results_dir.resolve() != default_results:
        ap.error("--pdf and --zip read results/; drop --results-dir")
    out: Path = args.results_dir
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_{HANDLE}"

    drug2genes = load_drug_gene(DATA / f"drug_gene_{HANDLE}.csv")
    disease_genes = load_disease_genes(DATA / f"disease_genes_{HANDLE}.txt")
    ppi = load_ppi(DATA / "interactions.csv")
    known = load_known(DATA / "associations.csv", DISEASE)
    drug_pw = load_pathways(DATA / "drugs.csv", "drug_id")
    dis_pw = load_pathways(DATA / "diseases.csv", "disease_id")[DISEASE]

    # Task 1 — bipartite network and per-drug target counts
    bip = build_bipartite(drug2genes)
    summary = summarize_drugs(drug2genes)
    _write_csv(out / f"drug_summary{sfx}.csv", ["drug", "num_targets"], summary)
    n_genes = sum(1 for _, d in bip.nodes(data=True) if d["bipartite"] == "gene")
    print(
        f"Bipartite graph: {len(drug2genes)} drugs, {n_genes} genes, {bip.number_of_edges()} edges"
    )
    counts = sorted({n for _, n in summary})
    print(
        "Targets per drug: "
        + ", ".join(
            f"{c}: {sum(1 for _, n in summary if n == c)} drugs" for c in counts
        )
    )

    # Task 2 — Jaccard similarity layer
    sim = similarity_edges(drug2genes)
    _write_csv(
        out / f"drug_similarity{sfx}.csv",
        ["drug1", "drug2", "similarity"],
        [(a, b, f"{w:.4f}") for a, b, w in sim],
    )
    sg = similarity_graph(sorted(drug2genes), sim)
    iso = sum(1 for n in sg if sg.degree(n) == 0)
    print(
        f"Similarity graph: {sg.number_of_nodes()} drugs, {sg.number_of_edges()} edges (Jaccard>0), {iso} isolated drugs"
    )
    print(
        "Top similarity pairs: " + ", ".join(f"{a}-{b} {w:.3f}" for a, b, w in sim[:3])
    )

    # Task 3 — proximity on drug-gene + PPI graph
    hetero = add_ppi(bip, ppi)
    prox = proximity_ranking(hetero, disease_genes)
    _write_csv(
        out / f"drug_priority{sfx}.csv",
        ["drug", "mean_distance", "num_targets", "genes_unreachable", "status", "rank"],
        [
            (
                p.drug,
                f"{p.mean_distance:.4f}",
                p.n_targets,
                p.n_unreachable,
                p.status,
                p.rank,
            )
            for p in prox
        ],
    )
    print(
        f"\nProximity to {DISEASE} genes {disease_genes} (graph: {hetero.number_of_nodes()} nodes, {hetero.number_of_edges()} edges)"
    )
    print(
        f"{'rank':>4} {'drug':<6} {'mean_dist':>9} {'targets':>7} {'pathways':<8} known"
    )
    for p in prox[:10]:
        print(
            f"{p.rank:>4} {p.drug:<6} {p.mean_distance:>9.4f} {p.n_targets:>7} {'+'.join(sorted(drug_pw[p.drug])):<8} {'*' if p.drug in known else ''}"
        )
    ranks = {p.drug: p.rank for p in prox}
    print(
        f"Distinct mean distances: {len({p.mean_distance for p in prox})}; unreachable drugs: {sum(p.n_unreachable > 0 for p in prox)}"
    )
    shared = [p.drug for p in prox[:TOP] if drug_pw[p.drug] & dis_pw]
    print(
        f"Top-{TOP} drugs sharing a pathway with {DISEASE} ({'+'.join(sorted(dis_pw))}): {len(shared)}/{TOP}"
    )

    # Bonus — RWR vs proximity
    rwr = rwr_ranking(hetero, disease_genes)
    rwr_rank = {d: r for d, _, r in rwr}
    prox_by_drug = {p.drug: p for p in prox}
    _write_csv(
        out / f"rwr_vs_proximity{sfx}.csv",
        ["drug", "rwr_score", "rwr_rank", "proximity_distance", "proximity_rank"],
        [
            (
                d,
                f"{s:.6e}",
                r,
                f"{prox_by_drug[d].mean_distance:.4f}",
                prox_by_drug[d].rank,
            )
            for d, s, r in rwr
        ],
    )
    cmp = compare_rankings(prox, rwr, TOP)
    print(
        f"\nRWR (restart 0.15) vs proximity: Spearman {cmp['spearman']:.4f}, top-{TOP} overlap {cmp['top_k_overlap']}/{TOP}"
    )
    print("RWR top-5: " + ", ".join(f"{d} {s:.4f}" for d, s, _ in rwr[:TOP]))
    print(
        f"Known {DISEASE} drugs (rank proximity / rank RWR): "
        + ", ".join(f"{d} {ranks[d]}/{rwr_rank[d]}" for d in sorted(known))
    )

    # Task 4 — figure
    draw_network(
        bip,
        out / f"network_drug_gene{sfx}.png",
        disease_genes,
        [p.drug for p in prox[:TOP]],
    )

    if args.pdf:
        pdf = compile_report_pdf(
            Path(__file__).with_name("report.tex"), PROJECT_ROOT / REPORT_NAME
        )
        print(f"\nWrote {pdf}")
    if args.zip:
        z = build_submission_zip(
            PROJECT_ROOT, PROJECT_ROOT / f"drug_repurposing_{HANDLE}.zip"
        )
        print(f"Wrote {z}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
