"""Command-line entry point: run the Lab 06 pipeline, write results, optionally build PDF/ZIP."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import pandas as pd

from gene_coexpression_networks.data import (
    EXPRESSION_CSV,
    HANDLE,
    PROJECT_ROOT,
    STATUS_CSV,
    Dataset,
    load_dataset,
    refresh_dataset,
)
from gene_coexpression_networks.enrichment import (
    ENRICHMENT_JSON,
    load_enrichment,
    refresh_enrichment,
)
from gene_coexpression_networks.network import (
    ISOLATED,
    MAIN_SIZE,
    association,
    build_graph,
    correlate,
    detect_modules,
    difference_within,
    hub_table,
    members,
    preprocess,
    threshold_table,
)
from gene_coexpression_networks.plot import draw_network

REPORT = f"report_{HANDLE}.pdf"


@dataclass(frozen=True)
class Analysis:
    """Everything the outputs and the report are built from."""

    log: pd.DataFrame
    expressed: list[str]
    corr: pd.DataFrame
    graph: nx.Graph
    modules: dict[str, int]
    hubs: pd.DataFrame
    tp53: pd.DataFrame
    chosen: int

    @property
    def chosen_genes(self) -> list[str]:
        return members(self.modules)[self.chosen]

    @property
    def backgrounds(self) -> dict[str, list[str]]:
        """Gene universes for the enrichment test."""
        return {"variable": list(self.log.index), "expressed": self.expressed}


def analyse(ds: Dataset) -> Analysis:
    """Run the pipeline; the interpreted module is the one with the smallest TP53 p-value."""
    log, expressed = preprocess(ds.expr)
    corr = correlate(log)
    graph = build_graph(corr)
    modules = detect_modules(graph)
    hubs = hub_table(graph, modules)
    tp53 = association(log, modules, ds.mutated, hubs)
    chosen = int(tp53.loc[tp53["P"].idxmin(), "Module"])
    return Analysis(log, expressed, corr, graph, modules, hubs, tp53, chosen)


def refresh_all() -> None:
    """Download all inputs, replacing the saved files only once every request has succeeded."""
    with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as tmp:
        targets = (EXPRESSION_CSV, STATUS_CSV, ENRICHMENT_JSON)
        expression, status, enrichment = new = [Path(tmp) / t.name for t in targets]
        refresh_dataset(expression, status)
        ds = load_dataset(expression, status)
        a = analyse(ds)
        refresh_enrichment(a.chosen_genes, a.backgrounds, ds.entrez, enrichment)
        for source, target in zip(new, targets):
            source.replace(target)


def _find_pdflatex() -> str:
    found = shutil.which("pdflatex")
    if found:
        return found
    mac_tex = Path("/Library/TeX/texbin/pdflatex")
    if mac_tex.is_file():
        return str(mac_tex)
    raise RuntimeError("pdflatex not found on PATH or /Library/TeX/texbin/pdflatex")


def compile_report_pdf(tex: Path, out: Path) -> Path:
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
    """Create the clean Moodle archive ``gene_coexpression_networks_<handle>.zip``."""
    root = Path(root).resolve()
    required = [
        root / name
        for name in ("README.txt", REPORT, "pyproject.toml", ".python-version")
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gene-coexpression-networks", description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="download the cBioPortal and g:Profiler data again (needs network)",
    )
    ap.add_argument(
        "--pdf", action="store_true", help=f"compile report.tex to {REPORT}"
    )
    ap.add_argument(
        "--zip",
        action="store_true",
        help=f"build gene_coexpression_networks_{HANDLE}.zip",
    )
    args = ap.parse_args(argv)
    out: Path = args.results_dir
    if (args.pdf or args.zip) and out.resolve() != PROJECT_ROOT / "results":
        ap.error("--pdf and --zip use results/; run them without --results-dir")
    out.mkdir(parents=True, exist_ok=True)

    if args.refresh:
        refresh_all()
    ds = load_dataset()
    a = analyse(ds)
    enrichment = load_enrichment(a.chosen_genes, a.backgrounds)
    thresholds = threshold_table(a.corr)

    print(
        f"{ds.expr.shape[1]} patients, {int(ds.mutated.sum())} with a TP53 mutation\n"
        f"Genes: {ds.counts['with_symbol']} with a symbol -> {ds.counts['complete']} without missing values"
        f" -> {ds.counts['unique']} unique -> {len(a.expressed)} expressed -> {len(a.log)} most variable"
    )
    isolated = sum(m == ISOLATED for m in a.modules.values())
    print(
        f"Network: {len(a.graph) - isolated} connected genes, {a.graph.number_of_edges()} edges, {isolated} isolated; "
        f"{len(members(a.modules))} modules, {len(members(a.modules, MAIN_SIZE))} with at least {MAIN_SIZE} genes"
    )
    print(f"\nThresholds\n{thresholds.round(3).to_string(index=False)}")
    print(f"\nTP53-mutated vs wild-type\n{a.tp53.to_string(index=False)}")
    n_mut, n_wt, p = difference_within(
        a.log, a.chosen_genes, ds.mutated, ~ds.fab.isin(["M6", "M7"])
    )
    print(
        f"M{a.chosen} without FAB M6/M7 patients ({n_mut} mutated vs {n_wt} wild-type): p = {p:.2g}"
    )
    print(f"\nInterpreted module: M{a.chosen} ({', '.join(a.chosen_genes)})")
    print(enrichment.to_string(index=False))

    def save(table: pd.DataFrame, name: str) -> None:
        table.to_csv(out / f"{name}_{HANDLE}.csv", index=False, float_format="%.6g")

    save(
        pd.DataFrame(a.modules.items(), columns=["Gene", "Module"]).sort_values(
            ["Module", "Gene"]
        ),
        "modules_tp53",
    )
    save(a.hubs, "hubs_tp53")
    save(thresholds, "thresholds")
    save(a.tp53, "tp53_association")
    save(enrichment, "enrichment_tp53")
    draw_network(a.graph, a.modules, a.hubs, out / f"network_tp53_{HANDLE}.png")
    print(f"\nWrote results to {out}")

    if args.pdf:
        tex = PROJECT_ROOT / "src/gene_coexpression_networks/report.tex"
        print(f"Wrote {compile_report_pdf(tex, PROJECT_ROOT / REPORT)}")
    if args.zip:
        dest = PROJECT_ROOT / f"gene_coexpression_networks_{HANDLE}.zip"
        print(f"Wrote {build_submission_zip(PROJECT_ROOT, dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
