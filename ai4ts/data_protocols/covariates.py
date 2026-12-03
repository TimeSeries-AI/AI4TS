"""Compatibility imports for ai4ts.data_protocols.covariates."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import sys

from .._deprecations import warn_deprecated_import
from .preparation import covariates

warn_deprecated_import(__name__, "ai4ts.data_protocols.preparation.covariates")
sys.modules[__name__] = covariates
