"""Keep credentials out of the SmartApi library's logs.

On any failed request SmartApi logs the full headers and body (API key, MPIN, session token) to the
console and to logs/<date>/app.log. This filter sits on the library's logger, so it covers both.
"""

from __future__ import annotations

import logging
import re

_HEADERS_AND_BODY = re.compile(r"Headers: .*?(?=, Response: |$)", re.S)
_TOKENS = re.compile(r"(?i)(['\"](?:jwtToken|refreshToken|feedToken|password|totp|clientcode|"
                     r"X-PrivateKey|Authorization)['\"]\s*:\s*)(['\"]).*?\2")


class RedactSecrets(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.secrets: set[str] = set()

    def add(self, *values: str | None) -> None:
        self.secrets.update(v for v in values if v)

    def clean(self, text: str) -> str:
        text = _HEADERS_AND_BODY.sub("[request details hidden]", text)
        text = _TOKENS.sub(r"\1'[hidden]'", text)
        for s in sorted(self.secrets, key=len, reverse=True):
            text = text.replace(s, "[hidden]")
        return text

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg, record.args = self.clean(record.getMessage()), ()
        return True


REDACTOR = RedactSecrets()


def protect_smartapi_logs(*secrets: str | None) -> None:
    """Call before using SmartApi, and again with session tokens once logged in."""
    import logzero

    REDACTOR.add(*secrets)
    if REDACTOR not in logzero.logger.filters:
        logzero.logger.addFilter(REDACTOR)
