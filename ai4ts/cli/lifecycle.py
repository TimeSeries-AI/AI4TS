"""CLI startup hooks applied before eager commands."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from ..home_config import remove_legacy_home
from .agent_contract import CommandError, ContractGroup


class CLIGroup(ContractGroup):
    def parse_args(self, ctx, args):
        # Eager help exits before the group callback runs.
        try:
            remove_legacy_home()
        except (OSError, ValueError, RuntimeError) as error:
            raise CommandError(str(error), category="ENVIRONMENT", fix="Check the AI4TS home settings.") from error
        return super().parse_args(ctx, args)
