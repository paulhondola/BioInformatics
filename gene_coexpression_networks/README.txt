Lab 06 — Gene co-expression networks, visualization & diseasome (Paul Hondola, GitHub: paulhondola). Python 3.12+; deps: numpy, pandas, scipy, networkx, matplotlib; pytest for tests; pdflatex only for --pdf.
1. Full pipeline (offline): uv sync && uv run gene-coexpression-networks
2. Compile report_paulhondola.pdf and build the ZIP: uv run gene-coexpression-networks --pdf --zip
3. Tests (no network, no pdflatex): uv run pytest -v. Download the data again (network): uv run gene-coexpression-networks --refresh
Outputs in results/: modules_tp53_paulhondola.csv (gene -> module, -1 = isolated), hubs_tp53_paulhondola.csv, network_tp53_paulhondola.png, thresholds_paulhondola.csv, tp53_association_paulhondola.csv, enrichment_tp53_paulhondola.csv.
Data: Lab 03 only has reads of the TP53 gene, so expression comes from TCGA AML (cBioPortal, laml_tcga_pan_can_atlas_2018): 173 patients, 14 with a TP53 mutation; FAB subtypes from laml_tcga_pub.
Method: log2(x+1), 500 most variable expressed genes, Spearman rho >= 0.6, weighted Louvain (seed 42), hubs = top 5 by intramodular strength, modules compared by TP53 status, g:Profiler on the most different one.
AI disclosure: code and report were written with Claude (Anthropic); results were checked with the tests in tests/, which compare the report's numbers with the pipeline.
