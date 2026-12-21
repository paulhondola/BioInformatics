Lab 08 — Machine learning on expression data (Paul Hondola). Python 3.12+; deps: numpy, scikit-learn, joblib, matplotlib; pytest for tests; pdflatex only for --pdf.
1. Full pipeline (offline, about 15 s; prints the numbers quoted in the report): uv sync && uv run machine-learning
2. Compile report_lab08_paulhondola.pdf and build the ZIP: uv run machine-learning --pdf --zip
3. Tests (no network, no pdflatex): uv run pytest -v
Outputs in results/: classification_report (RF + LogReg), confusion_rf, feature_importance, cluster_crosstab (K=2,3,4), sup_vs_unsup_scatter, pca_low_variance (bonus), repeated_splits (20 splits), pipeline_output (the printed numbers the report quotes; Random Forest scores can differ slightly on another CPU type).
Data: data/expression_matrix_paulhondola.csv = GTEx v8 TPM, 6 tissues x 80 samples from 480 different donors, 75 genes of KEGG hsa04115 (p53 signaling), last column Label.
Rebuild the data (network, 164 MB streamed, not saved): uv run python -m machine_learning.fetch
Method: log2(TPM+1), stratified 75/25 split; Random Forest and scaled Logistic Regression; PCA + KMeans on z-scores; pseudo-labels with 30% and 50% of the training labels hidden.
