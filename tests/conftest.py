import pytest

from roofscan.config import estate_paths
from roofscan.sample import SAMPLE_ID, generate


@pytest.fixture()
def data_dir(tmp_path):
    generate(estate_paths(SAMPLE_ID, tmp_path))
    return tmp_path


@pytest.fixture()
def sample_paths(data_dir):
    return estate_paths(SAMPLE_ID, data_dir)
