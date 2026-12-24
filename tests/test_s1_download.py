from urllib.parse import parse_qs

import pytest

from no_ship_sherlock.s1_download import (
    MissingCredentialsError,
    credentials_from_env,
    token_request,
)


def test_credentials_missing(monkeypatch):
    monkeypatch.delenv("CDSE_USERNAME", raising=False)
    monkeypatch.setenv("CDSE_PASSWORD", "x")
    with pytest.raises(MissingCredentialsError):
        credentials_from_env()


def test_credentials_present(monkeypatch):
    monkeypatch.setenv("CDSE_USERNAME", " me@example.com ")
    monkeypatch.setenv("CDSE_PASSWORD", "secret")
    assert credentials_from_env() == ("me@example.com", "secret")


def test_token_request_is_password_grant():
    req = token_request("me@example.com", "secret")
    assert req.get_method() == "POST"
    form = parse_qs(req.data.decode())
    assert form["grant_type"] == ["password"]
    assert form["client_id"] == ["cdse-public"]
    assert form["username"] == ["me@example.com"]
