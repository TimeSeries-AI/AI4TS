"""
The client module for interacting with the Time Series AI API.
"""

# Created by Wenjie Du <wdu@time-series.ai>
# SPDX-License-Identifier: Apache-2.0

import os
import re
import time
from time import monotonic, sleep

import numpy as np
import requests

from .config import API_PATH
from .home_config import (
    _preflight_credentials,
    account_token_saved,
    get_account_base_url,
    get_account_token,
    get_base_url,
    get_saved_account_token,
    parse_web_url,
    set_account_token,
)
from .refusals import classified, refusal, stated
from .utils import (
    check_file_size,
    determine_api_key,
    response_handler,
)
from .utils.logging import logger

# the list of supported AI models
MODEL_LIST = [
    "gungnir_v1",
]

_DEVICE_ERRORS = {
    "access_denied": "Device sign-in was denied.",
    "expired_token": "Device sign-in expired.",
    "invalid_grant": "The device sign-in code is invalid or has already been used.",
}


def _fixed(error):
    """Mark an account error whose message is fixed text, safe to publish in machine mode."""
    error.vetted = True
    return error


def _account_request(base_url, route, command, *, body=None, token=None):
    retry = f"Check the account API URL with ai4ts-cli config show, then retry ai4ts-cli {command}."
    try:
        with requests.request(
            "GET" if body is None else "POST",
            base_url + route,
            json=body,
            headers={"Authorization": f"Bearer {token}"} if token else None,
            timeout=10,
            allow_redirects=False,
            # An explicit auth handler prevents ambient netrc credentials from overriding the bearer token.
            auth=lambda prepared: prepared,
            proxies={"http": ""} if base_url.lower().startswith("http://") else None,
        ) as response:
            status = response.status_code
            if status == 401 and token:
                raise _fixed(
                    classified(
                        ValueError("The account API rejected the saved token. Run ai4ts-cli login."), "ENVIRONMENT"
                    )
                )
            if status == 429:
                raise _fixed(
                    classified(
                        ValueError(f"The account API is rate limiting requests. Wait, then run ai4ts-cli {command}."),
                        "ENVIRONMENT",
                    )
                )
            if status != 200 and (status != 400 or route != "/v1/device/token"):
                raise _fixed(classified(ValueError(f"The account API returned HTTP {status}. {retry}"), "ENVIRONMENT"))
            try:
                data = response.json()
            except ValueError:
                data = None
    except requests.Timeout:
        raise _fixed(classified(ValueError(f"The account API request timed out. {retry}"), "ENVIRONMENT")) from None
    except requests.RequestException:
        raise _fixed(classified(ValueError(f"Could not reach the account API. {retry}"), "ENVIRONMENT")) from None
    if not isinstance(data, dict):
        raise _fixed(classified(ValueError(f"The account API returned an invalid response. {retry}"), "ENVIRONMENT"))
    return status, data


def _account_text(value, limit):
    return isinstance(value, str) and 0 < len(value) <= limit and value.isprintable()


def _valid_bearer_token(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._~+/-]+=*", value) is not None


def login_account(show_verification):
    """Run the account device grant and save its bearer token after approval."""
    _preflight_credentials()
    base_url = get_account_base_url()
    client = {"client_id": "ai4ts"}
    _, grant = _account_request(base_url, "/v1/device/code", "login", body=client)
    interval, lifetime = grant.get("interval"), grant.get("expires_in")
    device_code, user_code = grant.get("device_code"), grant.get("user_code")
    uri = grant.get("verification_uri")
    invalid = "The account API returned an invalid device grant. Run ai4ts-cli login again."
    if (
        type(interval) is not int
        or interval <= 0
        or type(lifetime) is not int
        or lifetime <= 0
        or not _account_text(device_code, 512)
        or not _account_text(user_code, 32)
        or not _account_text(uri, 2048)
    ):
        raise _fixed(classified(ValueError(invalid), "ENVIRONMENT"))
    try:
        parse_web_url(uri)
        expires_at = monotonic() + lifetime
    except (ValueError, OverflowError):
        raise _fixed(classified(ValueError(invalid), "ENVIRONMENT")) from None

    show_verification(uri, user_code, grant.get("verification_uri_complete"))
    poll = dict(client, grant_type="urn:ietf:params:oauth:grant-type:device_code", device_code=device_code)
    while (remaining := expires_at - monotonic()) > 0:
        try:
            sleep(min(interval, remaining))
        except OverflowError:
            raise _fixed(classified(ValueError(invalid), "ENVIRONMENT")) from None
        if interval >= remaining or monotonic() >= expires_at:
            break
        status, data = _account_request(base_url, "/v1/device/token", "login", body=poll)
        if status == 200:
            token = data.get("access_token")
            if data.get("token_type") != "Bearer" or not _valid_bearer_token(token):
                raise _fixed(
                    classified(
                        ValueError("The account API returned an invalid token. Run ai4ts-cli login again."),
                        "ENVIRONMENT",
                    )
                )
            set_account_token(token, base_url)
            return
        error = data.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        if code == "authorization_pending":
            continue
        if code == "slow_down":
            interval += 5
            continue
        reason = _DEVICE_ERRORS.get(code) if isinstance(code, str) else None
        raise _fixed(
            classified(ValueError(f"{reason or 'Device sign-in failed.'} Run ai4ts-cli login again."), "ENVIRONMENT")
        )
    raise _fixed(classified(ValueError(f"{_DEVICE_ERRORS['expired_token']} Run ai4ts-cli login again."), "ENVIRONMENT"))


def get_account_profile():
    """Fetch the saved account's email and MFA state."""
    base_url = get_account_base_url()
    token = get_account_token(base_url)
    if not _valid_bearer_token(token):
        raise _fixed(classified(ValueError("No valid account token is saved. Run ai4ts-cli login."), "ENVIRONMENT"))
    _, data = _account_request(base_url, "/v1/me", "whoami", token=token)
    email, mfa_enabled = data.get("email"), data.get("mfa_enabled")
    if not _account_text(email, 254) or type(mfa_enabled) is not bool:
        raise _fixed(
            classified(
                ValueError("The account API returned an invalid profile. Run ai4ts-cli whoami again."), "ENVIRONMENT"
            )
        )
    return {"email": email, "mfa_enabled": mfa_enabled}


def revoke_account_token():
    """Revoke the saved token at the API that issued it. Returns False when that server could not be reached."""
    return account_revocation()[0] != "unconfirmed"


def account_revocation():
    """Revoke the saved token and say what happened: the branch and whether a saved entry was malformed.

    The branch is ``not_attempted`` (no valid saved token), ``acknowledged`` (HTTP 204), ``unauthorized`` (HTTP 401:
    already revoked or expired, not proof that this call revoked it) or ``unconfirmed`` (any other reply or none).
    """
    _preflight_credentials()
    token, base_url = get_saved_account_token()
    if not _valid_bearer_token(token):
        return "not_attempted", account_token_saved()
    try:
        with requests.request(
            "DELETE",
            base_url + "/v1/tokens/current",
            json=None,
            headers={"Authorization": f"Bearer {token}"},
            timeout=10,
            allow_redirects=False,
            auth=lambda prepared: prepared,
            proxies={"http": ""} if base_url.lower().startswith("http://") else None,
        ) as response:
            # 401 means the token is already revoked or expired, which is the goal.
            return {204: "acknowledged", 401: "unauthorized"}.get(response.status_code, "unconfirmed"), False
    except requests.RequestException:
        return "unconfirmed", False


class TimeSeriesAI:
    """The client for interacting with the Time Series AI API.

    Parameters
    ----------
    api_key:
        The API key to access the Time Series AI API.
        Defaults to TIMESERIESAI_API_KEY, then the shared credentials file.
    model:
        Name of the remote model.
    base_url:
        API server URL. Defaults to TIMESERIESAI_BASE_URL, then the shared config, then the public service.

    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gungnir_v1",
        *,
        base_url: str | None = None,
    ):
        self.api_key = determine_api_key(api_key)
        self.authorization = f"Bearer {self.api_key}"
        self.base_url = get_base_url(base_url)
        self.http_session = requests.session()

        assert model in MODEL_LIST, f"Model {model} is not supported. Please choose from {MODEL_LIST}"
        self.model = model

        self.chat_session_id = None
        self.max_file_size_in_mb = None
        self._response_progress = None
        self.last_status = None  # the HTTP status of the last successful request

    def _post(self, route, *, headers, **kwargs):
        with self.http_session.post(
            url=f"{self.base_url}{API_PATH}/{route}",
            headers={"authorization": self.authorization, **headers},
            stream=True,
            **kwargs,
        ) as response:
            try:
                response.raise_for_status()
            except requests.HTTPError as error:
                # A command may make several calls. Only the actual failed request can identify an upload.
                if response.status_code == 415 and getattr(response, "history", None) == []:
                    error.ai4ts_request_kind = "file" if kwargs.get("files") else "other"
                raise
            if not 200 <= response.status_code < 300:
                raise RuntimeError(f"Unexpected service response (HTTP {response.status_code})")
            self.last_status = response.status_code
            if self._response_progress is not None:
                return response_handler(response, progress=self._response_progress)
            return response_handler(response)

    def _require_session(self):
        if self.chat_session_id is None:
            raise stated(
                ValueError("Chat session is not initialized. Call learn or restore first."),
                "Obtain approval before ai4ts-cli service learn or restore; use the returned actual --session-id. Never invent an ID.",
                requires_approval=True,
            )

    def _post_to_endpoint(self, route, data, **options):
        self._require_session()
        headers = {
            "chat_session_id": self.chat_session_id,
            **{key: str(value) for key, value in options.items() if value is not None},
        }
        if data is None:
            return self._post(route, headers=headers)

        # A resumed session may not carry a local copy of the service's upload limit.
        if self.max_file_size_in_mb is not None and not check_file_size(data, self.max_file_size_in_mb):
            raise refusal(
                ValueError(f"File exceeds the maximum size limit of {self.max_file_size_in_mb} MB"),
                "UPLOAD_LIMIT_EXCEEDED",
                variant="choice",
                details={
                    "measured_bytes": os.path.getsize(data),
                    "maximum_bytes": int(self.max_file_size_in_mb * 1024 * 1024),
                },
            )
        with open(data, "rb") as stream:
            return self._post(route, headers=headers, files={"file": (os.path.basename(data), stream, "text/csv")})

    def learn(self, data: str) -> None:
        """Feed the data into AI model and let it learn from the context.
        This operation can be repeated multiple times to improve the performance,
        and such online learning process assumes the fed data is IID (independent and identically distributed).

        Returns
        -------
        None

        """
        # initialize the chat session first
        session_config = {
            "chat": {
                "models": [self.model],
                "timestamp": time.time(),
            }
        }
        result = self._post("init_chat", headers={"Accept": "application/json"}, json=session_config)
        session_id = result.get("chat_session_id") if isinstance(result, dict) else None
        if not isinstance(session_id, str) or not session_id.strip():
            error = RuntimeError("Service did not return a session ID")
            error.category = "ENVIRONMENT"
            raise error
        self.chat_session_id = session_id
        self.max_file_size_in_mb = result.get("max_file_size_in_mb")
        return self._post_to_endpoint("learn", data)

    def impute(self, data: str | None = None):
        """Impute the missing values in the data based on the learned AI model.

        data:
            The incomplete time series data to be imputed.

        Returns
        -------
        np.ndarray
            The imputed data.

        """
        result = self._post_to_endpoint("impute", data)
        return result

    def forecast(
        self,
        data: str | None = None,
        n_forecast_steps: int | None = None,
    ):
        """Forecast the future values based on the learned AI model.

        Parameters
        ----------
        data:
            The historic time series data to be used for forecasting.

        n_forecast_steps:
            The number of future steps to forecast for each sample.

        Returns
        -------
        np.ndarray
            The forecasting result.

        """
        kwargs = {
            "n_forecast_steps": n_forecast_steps,
        }
        return self._post_to_endpoint("forecast", data, **kwargs)

    def classify(self, data: str | None = None):
        """Classify the data based on the learned AI model.

        Parameters
        ----------
        data:
            The time series samples to be classified.

        Returns
        -------
        np.ndarray
            The classification result.

        """
        return self._post_to_endpoint("classify", data)

    def detect(
        self,
        data: str | None = None,
        anomaly_rate: float = 0.01,
    ):
        """Detect the anomalies in the data based on the learned AI model

        Parameters
        ----------
        data:
            The time series data to be clustered.

        anomaly_rate:
            The expected anomaly rate in the data.
            This is used to adjust the sensitivity of the anomaly detection algorithm.
            A higher value means more anomalies will be detected,
            while a lower value means fewer anomalies will be detected.

        Returns
        -------
        np.ndarray
            The anomaly detection result.

        """
        kwargs = {
            "anomaly_rate": anomaly_rate,
        }
        return self._post_to_endpoint(
            "detect",
            data,
            **kwargs,
        )

    def cluster(
        self,
        data: str | None = None,
        n_clusters: int | None = None,
    ):
        """Cluster the data based on the learned AI model.

        Parameters
        ----------
        data:
            The time series data to be clustered.

        n_clusters:
            Number of clusters to form.

        Returns
        -------
        np.ndarray
            The clustering result.

        """
        kwargs = {
            "n_clusters": n_clusters,
        }
        return self._post_to_endpoint(
            "cluster",
            data,
            **kwargs,
        )

    def clean(
        self,
        data: str | None = None,
        anomaly_rate: float = 0,
    ):
        """Clean the given data based on the learned AI model.
        Remove the noise and outliers from the data and reconstruct it.

        Parameters
        ----------
        data:
            The time series data to be clustered.

        anomaly_rate:
            The expected anomaly rate in the data.
            This is used to adjust the sensitivity of the anomaly detection algorithm.
            A higher value means more anomalies will be detected,
            while a lower value means fewer anomalies will be detected.

        Returns
        -------
        np.ndarray
            The cleaned data.

        """
        kwargs = {
            "anomaly_rate": anomaly_rate,
        }
        return self._post_to_endpoint(
            "clean",
            data,
            **kwargs,
        )

    def generate(self) -> np.ndarray:
        """Generate synthetic data based on the learned AI model.
        The generated data will bear similar statistical properties as the original data fed into the AI model previously.

        Returns
        -------
        np.ndarray
            The generated synthetic data.

        """

    def persist(
        self,
        alias: str | None = None,
    ) -> None:
        """Persist the current session of the AI model learned context.

        Returns
        -------
        session_id:
            The session ID to be used for restoring the AI model context.
        """
        self._require_session()
        self._post("persist", headers={"chat_session_id": self.chat_session_id, "alias": alias or ""})

    def restore(self, session_id: str) -> None:
        """Restore the AI model context from the persisted session with the given session ID.

        Returns
        -------
        None

        """
        result = self._post("restore", headers={"chat_session_id": session_id})
        self.max_file_size_in_mb = result.get("max_file_size_in_mb") if isinstance(result, dict) else None
        if session_id != self.chat_session_id:
            self.chat_session_id = session_id
            logger.info(f"Switched session to {self.chat_session_id}")
