"""Compatibility imports for ai4ts.data_protocols.schemas."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .contracts import schemas

warn_deprecated_import(__name__, "ai4ts.data_protocols.contracts.schemas")
sys.modules[__name__] = schemas
