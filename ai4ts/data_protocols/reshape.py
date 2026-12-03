"""Compatibility imports for ai4ts.data_protocols.reshape."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .tabular import reshape

warn_deprecated_import(__name__, "ai4ts.data_protocols.tabular.reshape")
sys.modules[__name__] = reshape
