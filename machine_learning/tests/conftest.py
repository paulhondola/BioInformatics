import pytest

from machine_learning.data import load_dataset


@pytest.fixture(scope="session")
def ds():
    return load_dataset()
