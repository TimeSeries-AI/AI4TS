"""Compatibility imports for ai4ts.data_protocols.profile."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .profiling import dataset

warn_deprecated_import(__name__, "ai4ts.data_protocols.profiling.dataset")
sys.modules[__name__] = dataset
