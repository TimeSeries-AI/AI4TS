"""Compatibility imports for ai4ts.data_protocols.analysis."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .profiling import analysis_plans

warn_deprecated_import(__name__, "ai4ts.data_protocols.profiling.analysis_plans")
sys.modules[__name__] = analysis_plans
