import pytest


@pytest.fixture
def anyio_backend():
    # Run async tests on asyncio only (not trio).
    return "asyncio"
