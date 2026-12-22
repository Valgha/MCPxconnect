"""Save Angel One credentials to .env with hidden input, then test the login (read-only).

    python -m trading_bot.setup_env

Values are never printed or logged. Press Enter to keep a value that is already saved.
"""

from __future__ import annotations

import base64
import binascii
import getpass
import re
import sys
from pathlib import Path

from .config import ROOT

FIELDS = [
    ("ANGEL_API_KEY", "API key (My APIs page)"),
    ("ANGEL_CLIENT_CODE", "Client code (your Angel One login ID)"),
    ("ANGEL_MPIN", "MPIN (4 digits)"),
    ("ANGEL_TOTP_SECRET", "TOTP secret (long text code next to the QR code)"),
]


def normalise(name: str, value: str) -> str:
    value = value.strip().strip("\"'")
    if name == "ANGEL_TOTP_SECRET":
        return re.sub(r"[\s-]", "", value).upper()
    if name == "ANGEL_CLIENT_CODE":
        return value.upper()
    return value


def problem(name: str, value: str) -> str | None:
    """Why the value can't be right, or None. Messages never contain the value."""
    if not value:
        return "it is empty"
    if re.search(r"\s", value) or not value.isprintable():
        return "it contains spaces or hidden characters"
    if name == "ANGEL_CLIENT_CODE" and re.fullmatch(r"\d{4}", value):
        return "that looks like your PIN; enter the client ID you log in with (see My Profile)"
    if name == "ANGEL_MPIN" and not re.fullmatch(r"\d{4}", value):
        return "an MPIN is exactly 4 digits"
    if name == "ANGEL_TOTP_SECRET":
        if re.fullmatch(r"\d{6}", value):
            return "that is the 6-digit code; use the long text code next to the QR code"
        try:
            raw = base64.b32decode(value + "=" * (-len(value) % 8))
        except (binascii.Error, ValueError):
            return "it is not a valid TOTP secret (letters A-Z and digits 2-7 only)"
        if len(raw) < 10:
            return "it is too short to be a TOTP secret"
    return None


def read_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    pairs = (line.split("=", 1) for line in path.read_text(encoding="utf-8-sig").splitlines()
             if "=" in line and not line.lstrip().startswith("#"))
    return {k.strip(): v.strip() for k, v in pairs}


def write_env(path: Path, values: dict[str, str]) -> None:
    """Replace only the given keys; every other line and comment is kept."""
    source = path if path.exists() else path.with_name(".env.example")
    lines = source.read_text(encoding="utf-8-sig").splitlines() if source.exists() else []
    left = dict(values)
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip()
        if key in left and "=" in line:
            lines[i] = f"{key}={left.pop(key)}"
    lines += [f"{k}={v}" for k, v in left.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    path = ROOT / ".env"
    saved = read_env(path)
    print("Nothing you type or paste will be shown. Press Enter after each one.\n")
    values = {}
    for name, label in FIELDS:
        can_keep = bool(saved.get(name)) and problem(name, saved[name]) is None \
            and not (name == "ANGEL_API_KEY" and len(saved[name]) != 8)
        keep = " [Enter = keep saved value]" if can_keep else ""
        unusual = None
        while True:
            typed = normalise(name, getpass.getpass(f"{label}{keep}: "))
            if not typed and can_keep:
                break
            why = problem(name, typed)
            if why is None and name == "ANGEL_API_KEY" and len(typed) != 8 and typed != unusual:
                unusual = typed
                why = (f"API keys are usually 8 characters and this has {len(typed)}; copy it with the "
                       "page's copy button (or enter the same value again if it is right)")
            if why is None:
                values[name] = typed
                print("  ok")
                break
            print(f"  Not accepted: {why}. Try again.")
    write_env(path, values)
    print("\nSaved to .env. Testing the login (read-only)...\n")

    from .__main__ import main as cli
    code = cli(["--log-level", "ERROR", "check-login"])
    if code:
        print("\nNot working yet. 'Invalid API Key' = the API key is wrong (copy it, don't retype it: "
              "capital I and small l look alike). 'Invalid totp' = the client ID or TOTP secret is wrong. "
              "Run this again to correct a value.")
    return code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled; nothing was saved.")
        sys.exit(1)
