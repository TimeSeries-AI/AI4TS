"""Compatibility imports for ai4ts.data_protocols.semantics."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .metadata import feature_semantics

warn_deprecated_import(__name__, "ai4ts.data_protocols.metadata.feature_semantics")
sys.modules[__name__] = feature_semantics
