"""CLI startup hooks applied before eager commands."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import click

from ..home_config import remove_legacy_home


class CLIGroup(click.Group):
    def parse_args(self, ctx, args):
        # Eager help exits before the group callback runs.
        try:
            remove_legacy_home()
        except (OSError, ValueError, RuntimeError) as error:
            raise click.ClickException(str(error)) from error
        return super().parse_args(ctx, args)
