"""Source-bound general time-series analysis with optional statistical backends."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from .capabilities import available_methods

__all__ = [
    "adjust_confirmatory",
    "available_methods",
    "compare_baselines",
    "diagnose",
    "inspect_analysis",
    "run_test",
]


def __getattr__(name):
    if name in ("diagnose", "compare_baselines"):
        from . import artifacts

        return getattr(artifacts, name)
    if name == "inspect_analysis":
        from .verify import inspect_analysis

        return inspect_analysis
    if name in ("run_test", "adjust_confirmatory"):
        from . import statistical_tests

        return getattr(statistical_tests, name)
    raise AttributeError(name)
