Lab 05 — Clustering + phylogenetics (Paul Hondola). Python 3.12+; deps: numpy, scikit-learn, scipy, biopython, matplotlib; pytest for tests; pdflatex only for --pdf.
1. Full pipeline (offline; prints the tables quoted in notes.pdf, the few extra facts there are recomputed with the package's functions): uv sync && uv run clustering
2. Compile notes.pdf and build the ZIP: uv run clustering --pdf --zip
3. Tests (no network, no pdflatex): uv run pytest -v
Outputs in results/: kmer_freqs_paulhondola.csv, silhouette_paulhondola.csv (every K / eps setting), clusters_paulhondola.csv, comparison_paulhondola.csv (ARI + monophyly vs tree),
dendrogram_paulhondola.png, pca_paulhondola.png, tree_clusters_paulhondola.png.
Data (copied from Lab 04, not imported): data/tp53_cds.fasta = TP53 CDS of 12 vertebrates (NCBI RefSeq); data/tree_paulhondola.nwk = Lab 04 NJ tree (Jukes-Cantor, rooted on the fish).
Method: 64 overlapping 3-mer frequencies, Euclidean distance; hierarchical (average linkage) and K-means for K=2..6, DBSCAN over every pairwise distance as eps; Silhouette picks the best.
