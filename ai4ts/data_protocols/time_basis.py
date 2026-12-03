"""Compatibility imports for ai4ts.data_protocols.time_basis."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from .._deprecations import warn_deprecated_import as _warn_deprecated_import
from .temporal.selection import (
    _selection as _selection,
)
from .temporal.selection import (
    create_time_selection_plan as create_time_selection_plan,
)
from .temporal.time_basis import (
    _derived as _derived,
)
from .temporal.time_basis import (
    _grid_support as _grid_support,
)
from .temporal.time_basis import (
    preview_time_basis as preview_time_basis,
)

_warn_deprecated_import(
    __name__, "ai4ts.data_protocols.temporal.time_basis and ai4ts.data_protocols.temporal.selection"
)
