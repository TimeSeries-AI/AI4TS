"""Compatibility imports for ai4ts.data_protocols.date_parts."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .temporal import date_parts

warn_deprecated_import(__name__, "ai4ts.data_protocols.temporal.date_parts")
sys.modules[__name__] = date_parts
