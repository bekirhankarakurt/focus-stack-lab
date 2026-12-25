"""Tests that the public package API is complete and consistent."""

import focus_stack


def test_every_exported_name_exists() -> None:
    for name in focus_stack.__all__:
        assert hasattr(focus_stack, name), name


def test_version_matches_changelog_entry() -> None:
    assert focus_stack.__version__ == "0.1.0"
