# BioInformatics — Lab Projects

Python lab assignments (managed with `uv`, one project per folder). Each has its brief in `docs/task.md` (Romanian).

| Folder | Topic | Tasks (points) |
|---|---|---|
| [`sequence_alignment/`](sequence_alignment/) | Sequence alignment | Pairwise distances (3), global vs. local alignment (4), online MSA with Clustal Omega (3), bonus semiglobal (+1) |
| [`fastq_and_ngs/`](fastq_and_ngs/) | Formats & NGS | PubMed parsing (2), FASTA copy (2), FASTQ QC (3), VCF → PubMed (3), bonus QC plot (+1) |
| [`phylogenetics/`](phylogenetics/) | Phylogenetics | Distance matrix for ≥10 sequences (3), Neighbor-Joining tree + cluster interpretation (4), compare with Clustal Omega MSA and mark conserved regions (3), bonus tree plot (+1) |
| [`clustering/`](clustering/) | Clustering + phylogeny (extends the phylogenetics tree) | Reuse dataset and tree (1), two clustering methods with Silhouette (3), dendrogram/PCA/annotated tree (3), clusters vs. clades (2), report (1), bonus third method (+1) |
| [`drug_repurposing/`](drug_repurposing/) | Network drug repurposing (simulated Lab 9 data) | Bipartite drug–gene network + summary (2), Jaccard drug-similarity layer (3), disease proximity ranking (3), network figure (1), report (1), bonus RWR vs. proximity (+1) |
| [`gene_coexpression_networks/`](gene_coexpression_networks/) | Gene co-expression networks & diseasome | TCGA AML data and preprocessing (2), correlation network with Louvain modules (3), network figure and hub genes (3), enrichment + diseasome report (2) |
| [`machine_learning/`](machine_learning/) | Machine learning on expression data | Data prep (1), Random Forest (3), PCA + KMeans (2), pseudo-labelling (2), report; bonus Logistic Regression (+1) and low-variance PCA (+1) |

## Running a project

```bash
cd <folder>
uv sync
uv run <package-name>      # e.g. uv run sequence-alignment
uv run pytest -v
```

Python 3.12+. See each project's README for details (`sequence_alignment/README.txt`, `fastq_and_ngs/README.txt`, `phylogenetics/README.txt`, `clustering/README.txt`, `drug_repurposing/README.txt`, `gene_coexpression_networks/README.txt` and `machine_learning/README.txt` are filled in).
