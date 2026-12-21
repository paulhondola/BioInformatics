Lab 09 — Drug repurposing (Paul Hondola). Python 3.12+; deps: networkx, numpy, scipy, matplotlib; pytest for tests; pdflatex only for --pdf.
1. Full pipeline (offline; prints the tables quoted in the report): uv sync && uv run drug-repurposing
2. Compile report_repurposing_paulhondola.pdf and build the ZIP: uv run drug-repurposing --pdf --zip
3. Tests (no network, no pdflatex): uv run pytest -v
Deliverables in results/: drug_summary_paulhondola.csv, drug_similarity_paulhondola.csv, drug_priority_paulhondola.csv, network_drug_gene_paulhondola.png; extra: rwr_vs_proximity_paulhondola.csv (bonus). Report: report_repurposing_paulhondola.pdf (3 pages max).
Data (copied from the course repo bioinf-y4-lab, labs/09_repurposing/data, simulated): drug_gene_paulhondola.csv = targets.csv renamed to drug,gene; disease_genes_paulhondola.txt = D03 module from modules.csv; interactions.csv, associations.csv, drugs.csv, diseases.csv unchanged. The per-handle files named in the brief were not provided, so they are derived this way.
Method: bipartite drug-gene graph; Jaccard on target sets; proximity = mean shortest path drug -> 3 D03 genes on drug-gene + PPI graph (unreachable -> max finite + 1, flagged); bonus RWR (restart 0.15) compared with Spearman and top-5 overlap.
