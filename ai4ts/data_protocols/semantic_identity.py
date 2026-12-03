"""Compatibility imports for ai4ts.data_protocols.semantic_identity."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .metadata import semantic_identity

warn_deprecated_import(__name__, "ai4ts.data_protocols.metadata.semantic_identity")
sys.modules[__name__] = semantic_identity
