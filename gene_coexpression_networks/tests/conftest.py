import pytest

from gene_coexpression_networks.__main__ import analyse
from gene_coexpression_networks.data import load_dataset


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def analysis(dataset):
    return analyse(dataset)
