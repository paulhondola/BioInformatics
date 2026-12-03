import pytest

from clustering.data import PROJECT_ROOT, load_dataset


@pytest.fixture(scope="session")
def dataset():
    return load_dataset(
        PROJECT_ROOT / "data/tp53_cds.fasta",
        PROJECT_ROOT / "data/tree_paulhondola.nwk",
    )
