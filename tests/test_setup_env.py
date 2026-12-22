import logging

from trading_bot.broker.log_redaction import RedactSecrets
from trading_bot.setup_env import normalise, problem, read_env, write_env

SECRET = "JBSWY3DPEHPK3PXPJBSWY3DPEH"   # made-up base32 text, not a real secret


def test_totp_secret_checks():
    assert "6-digit" in problem("ANGEL_TOTP_SECRET", "123456")
    assert "not a valid" in problem("ANGEL_TOTP_SECRET", "HELLO-WORLD-0189")
    assert "too short" in problem("ANGEL_TOTP_SECRET", "JBSWY3DP")
    assert problem("ANGEL_TOTP_SECRET", normalise("ANGEL_TOTP_SECRET", " jbsw y3dp ehpk 3pxp jbsw y3dp eh ")) is None


def test_other_fields():
    assert problem("ANGEL_MPIN", "12345") and problem("ANGEL_MPIN", "12a4")
    assert problem("ANGEL_MPIN", "0000") is None
    assert problem("ANGEL_API_KEY", "") and problem("ANGEL_API_KEY", "ab\x16cd")
    assert normalise("ANGEL_CLIENT_CODE", " a123 ") == "A123"


def test_write_keeps_other_lines_and_safety_lock(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nANGEL_API_KEY=\nPANEL_TOKEN=x\nLIVE_TRADING_CONFIRMED=no\n", encoding="utf-8")
    write_env(env, {"ANGEL_API_KEY": "k1", "ANGEL_TOTP_SECRET": SECRET})
    text = env.read_text(encoding="utf-8")
    assert text.startswith("# comment\nANGEL_API_KEY=k1\n")
    got = read_env(env)
    assert got["PANEL_TOKEN"] == "x" and got["LIVE_TRADING_CONFIRMED"] == "no"
    assert got["ANGEL_TOTP_SECRET"] == SECRET


def test_pin_is_not_accepted_as_client_code():
    assert "PIN" in problem("ANGEL_CLIENT_CODE", "0000")
    assert problem("ANGEL_CLIENT_CODE", "A123456") is None


def test_library_logs_are_redacted():
    r = RedactSecrets()
    r.add("KEY12345", "JWT-abc")
    msg = ("Error occurred while making a POST request to https://x. Error: Invalid totp. URL: https://x, "
           "Headers: {'X-PrivateKey': 'KEY12345'}, Request: {'clientcode': 'A1', 'password': '9753', "
           "'totp': '111222'}, Response: {'status': False, 'message': 'Invalid totp'}")
    rec = logging.LogRecord("x", logging.ERROR, "", 0, msg, (), None)
    assert r.filter(rec)
    out = rec.getMessage()
    assert "Invalid totp" in out and "Response" in out
    for secret in ("KEY12345", "9753", "111222", "A1"):
        assert secret not in out
    # the other SmartApi format ends in Response: <exception>; stray tokens are caught by value and by name
    assert "JWT-abc" not in r.clean("socket error JWT-abc")
    assert "zzz" not in r.clean("{'jwtToken': 'zzz'}")


def test_wrong_api_key_is_an_error_not_login_ok():
    import pytest

    from trading_bot.broker.angelone import AngelOneBroker
    from trading_bot.broker.base import BrokerError
    from trading_bot.config import AngelCredentials

    class Api:
        def __init__(self, resp): self.resp = resp
        def rmsLimit(self): return self.resp

    b = AngelOneBroker(AngelCredentials("k", "c", "0000", "s"))
    b._api = Api({"success": False, "message": "Invalid API Key", "errorCode": "AG8004", "data": ""})
    with pytest.raises(BrokerError, match="Invalid API Key"):
        b.funds()
    b._api = Api({"status": True, "data": {"availablecash": "5"}})
    assert b.funds() == {"availablecash": "5"}


def test_download_can_close_without_logging_the_account_out():
    from trading_bot.broker.angelone import AngelOneBroker
    from trading_bot.config import AngelCredentials

    calls = []

    class Api:
        def terminateSession(self, code): calls.append(code)

    for logout, expected in ((False, []), (True, ["c"])):
        b = AngelOneBroker(AngelCredentials("k", "c", "0000", "s"))
        b._api = Api()
        b.close(logout=logout)
        assert calls == expected and b._api is None
