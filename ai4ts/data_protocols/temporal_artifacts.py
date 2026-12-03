"""Compatibility imports for ai4ts.data_protocols.temporal_artifacts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .temporal import artifacts

warn_deprecated_import(__name__, "ai4ts.data_protocols.temporal.artifacts")
sys.modules[__name__] = artifacts
