"""API key resolution for the TimeSeries.AI client."""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

from ..home_config import get_api_key
from ..refusals import classified


def determine_api_key(api_key: str | None = None) -> str:
    """Determine the API key from the environment variable or the local config if not given.

    Parameters
    ----------
    api_key:
        The passed-in API key to access TimeSeries AI. If not provided,
        the function will try to load the API key from the environment variable or the local config.

    Returns
    -------
    api_key: str
        The API key to access TimeSeries AI

    """
    api_key = get_api_key(api_key)
    if api_key is None:
        raise classified(
            ValueError(
                "API key not configured. Pass api_key, set TIMESERIESAI_API_KEY, or use ai4ts-cli config set-key."
            ),
            "ENVIRONMENT",
        )
    return api_key
