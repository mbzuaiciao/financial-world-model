"""Check that uv installs the source package into the environment."""

import financial_world_model


def test_package_imports():
    assert financial_world_model.__doc__
