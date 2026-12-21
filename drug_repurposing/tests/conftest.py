import pytest

from drug_repurposing.data import (
    DATA,
    HANDLE,
    load_disease_genes,
    load_drug_gene,
    load_ppi,
)
from drug_repurposing.network import add_ppi, build_bipartite


@pytest.fixture(scope="session")
def drug2genes():
    return load_drug_gene(DATA / f"drug_gene_{HANDLE}.csv")


@pytest.fixture(scope="session")
def disease_genes():
    return load_disease_genes(DATA / f"disease_genes_{HANDLE}.txt")


@pytest.fixture(scope="session")
def hetero(drug2genes):
    return add_ppi(build_bipartite(drug2genes), load_ppi(DATA / "interactions.csv"))
