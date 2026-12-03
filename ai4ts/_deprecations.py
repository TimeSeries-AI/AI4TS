"""Warnings for retained cross-package imports."""

# SPDX-License-Identifier: Apache-2.0

from warnings import warn


def warn_deprecated_import(old, replacement):
    warn(f"{old} is deprecated. Use {replacement} instead.", DeprecationWarning, stacklevel=3)
