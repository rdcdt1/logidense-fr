import pytest
import requests

import eval.datasets as ds


class FakeResp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload if payload is not None else {"rows": []}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code}", response=self)


def test_retry_transient_then_success(monkeypatch):
    calls = {"n": 0}

    def fake_get(url, params=None, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResp(500)
        return FakeResp(200, {"rows": [{"row": {"x": 1}}]})

    monkeypatch.setattr(ds.requests, "get", fake_get)
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    out = ds._get_rows_with_retry({"dataset": "d"})
    assert out == [{"x": 1}]
    assert calls["n"] == 2


def test_no_retry_on_404(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        return FakeResp(404)

    monkeypatch.setattr(ds.requests, "get", fake_get)
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    with pytest.raises(requests.exceptions.HTTPError):
        ds._get_rows_with_retry({"dataset": "d"})


def test_retry_exhausts(monkeypatch):
    def fake_get(url, params=None, timeout=None):
        return FakeResp(503)

    monkeypatch.setattr(ds.requests, "get", fake_get)
    monkeypatch.setattr(ds.time, "sleep", lambda s: None)
    with pytest.raises(requests.exceptions.HTTPError):
        ds._get_rows_with_retry({"dataset": "d"}, attempts=3)