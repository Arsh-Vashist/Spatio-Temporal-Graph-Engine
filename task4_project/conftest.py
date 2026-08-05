"""
conftest.py
-------------
pytest configuration -- the --run-db-tests flag MUST live here, not inside
test_regression_suite.py itself, or pytest fails to register it before
parsing command-line arguments.
"""

def pytest_addoption(parser):
    parser.addoption("--run-db-tests", action="store_true", default=False,
                      help="Run tests that require a live, disposable Neo4j database")