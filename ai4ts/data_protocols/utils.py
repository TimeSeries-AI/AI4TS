"""Compatibility imports for ai4ts.data_protocols.utils."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .tabular import array_operations

warn_deprecated_import(__name__, "ai4ts.data_protocols.tabular.array_operations")
sys.modules[__name__] = array_operations
