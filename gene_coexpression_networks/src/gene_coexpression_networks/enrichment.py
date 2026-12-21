"""GO/KEGG enrichment of one module with g:Profiler, saved so the pipeline runs offline."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from gene_coexpression_networks.data import PROJECT_ROOT

ENRICHMENT_JSON: Path = PROJECT_ROOT / "data/gprofiler_module.json"
GPROFILER_URL = "https://biit.cs.ut.ee/gprofiler/api/gost/profile/"
FIELDS = ("source", "native", "name", "p_value", "intersection_size", "term_size")
COLUMNS = ["Background", "Source", "Term", "Name", "AdjustedP", "Overlap", "TermSize"]


def _digest(background: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(background)).encode()).hexdigest()


def _query(genes: list[str], background: list[str], entrez: pd.Series) -> dict:
    body = {
        "organism": "hsapiens",
        "query": [str(entrez[g]) for g in genes],
        "sources": ["GO:BP", "KEGG"],
        "user_threshold": 0.05,
        "significance_threshold_method": "g_SCS",
        "domain_scope": "custom",
        "background": [str(entrez[g]) for g in background],
        "numeric_ns": "ENTREZGENE_ACC",
        "no_evidences": True,
    }
    request = urllib.request.Request(
        GPROFILER_URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def refresh_enrichment(
    genes: list[str],
    backgrounds: dict[str, list[str]],
    entrez: pd.Series,
    path: Path = ENRICHMENT_JSON,
) -> None:
    """Query g:Profiler once per background and save the terms with the genes that produced them."""
    saved = {"genes": sorted(genes), "backgrounds": {}}
    for name, background in backgrounds.items():
        reply = _query(sorted(genes), background, entrez)
        saved["version"] = reply["meta"]["version"]
        saved["backgrounds"][name] = {
            "size": len(background),
            "sha256": _digest(background),
            "terms": [{f: t[f] for f in FIELDS} for t in reply["result"]],
        }
    path.write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8")


def load_enrichment(
    genes: list[str],
    backgrounds: dict[str, list[str]],
    path: Path = ENRICHMENT_JSON,
) -> pd.DataFrame:
    """Return the saved terms; raise ``ValueError`` if they were computed for other genes or backgrounds."""
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["genes"] != sorted(genes):
        raise ValueError(
            f"{path} was computed for a different module; run with --refresh to update it"
        )
    digests = {name: result["sha256"] for name, result in saved["backgrounds"].items()}
    if digests != {name: _digest(b) for name, b in backgrounds.items()}:
        raise ValueError(
            f"{path} was computed for a different background; run with --refresh to update it"
        )
    rows = [
        [name, *(term[f] for f in FIELDS)]
        for name, result in saved["backgrounds"].items()
        for term in sorted(result["terms"], key=lambda t: (t["p_value"], t["native"]))
    ]
    return pd.DataFrame(rows, columns=COLUMNS)
