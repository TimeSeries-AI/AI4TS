"""Compatibility imports for ai4ts.data_protocols.forecast_windows."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .preparation import forecast_windows

warn_deprecated_import(__name__, "ai4ts.data_protocols.preparation.forecast_windows")
sys.modules[__name__] = forecast_windows
