"""pytest reads this file by itself. A test with an argument called "agent" gets the one below."""

import pytest

from play.agent import Agent


@pytest.fixture(scope="session")
def agent():
    """The trained 5x5 network. All tests share one, so that its search is compiled only once."""
    return Agent.load()
