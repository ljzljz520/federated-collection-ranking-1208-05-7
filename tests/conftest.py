import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pytest

from federated_ranking.data import generate_datasets
from federated_ranking.service import FederatedSearchService


@pytest.fixture(scope="session")
def datasets():
    return generate_datasets()


@pytest.fixture(scope="session")
def service(datasets):
    svc = FederatedSearchService(datasets)
    yield svc
    svc.shutdown()
