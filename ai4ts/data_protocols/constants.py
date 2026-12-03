"""Compatibility imports for ai4ts.data_protocols.constants."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .contracts import constants

warn_deprecated_import(__name__, "ai4ts.data_protocols.contracts.constants")
sys.modules[__name__] = constants
