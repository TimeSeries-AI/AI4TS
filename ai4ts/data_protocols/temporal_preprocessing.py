"""Compatibility imports for ai4ts.data_protocols.temporal_preprocessing."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .temporal import plans

warn_deprecated_import(__name__, "ai4ts.data_protocols.temporal.plans")
sys.modules[__name__] = plans
