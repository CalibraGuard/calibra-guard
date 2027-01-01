
import os


API_TOKEN_ENV_VAR = "CALIBRAGUARD_API_TOKEN"
MIN_API_TOKEN_LENGTH = 32


def get_api_token() -> str:
    """
    Retrieve and validate the API authentication token.

    The token must be provided through the process environment.
    No default or hardcoded token is permitted.
    """

    token = os.environ.get(API_TOKEN_ENV_VAR)

    if not token:
        raise RuntimeError(
            f"Required environment variable {API_TOKEN_ENV_VAR} is not set."
        )

    if len(token) < MIN_API_TOKEN_LENGTH:
        raise RuntimeError(
            f"{API_TOKEN_ENV_VAR} must contain at least "
            f"{MIN_API_TOKEN_LENGTH} characters."
        )

    return token
