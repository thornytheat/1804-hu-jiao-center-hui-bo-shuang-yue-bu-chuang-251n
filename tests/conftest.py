import pytest
from callbackbench.workflow import Session

@pytest.fixture(scope='session')
def session():
    return Session()
