"""Compatibility imports for ai4ts.data_protocols.validation."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .contracts import validation

warn_deprecated_import(__name__, "ai4ts.data_protocols.contracts.validation")
sys.modules[__name__] = validation
