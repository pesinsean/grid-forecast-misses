import pytest

from forecast_misses import download
from forecast_misses.config import CITIES, YEARS
from forecast_misses.dataset import city_file_name


class FakeResponse:
    def __init__(self, status=200, chunks=(), hourly=None):
        self.status_code = status
        self.chunks = chunks
        self.hourly = hourly

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size):
        return iter(self.chunks)

    def json(self):
        return {"hourly": self.hourly}


HOURLY = {"time": ["2020-01-01T00:00"], **{v: [1.0] for v in download.HOURLY_VARS}}


def test_eia_download_saves_every_half_year_and_skips_files_it_has(tmp_root, monkeypatch):
    raw = tmp_root / "data" / "raw"
    raw.mkdir(parents=True)
    kept = raw / "EIA930_BALANCE_2019_Jan_Jun.csv"
    kept.write_bytes(b"x" * 1_000_001)
    urls = []

    def get(url, **kwargs):
        urls.append(url)
        return FakeResponse(chunks=[b"a,", b"b"])

    monkeypatch.setattr(download.requests, "get", get)
    download.download_eia()
    assert len(urls) == 2 * len(YEARS) - 1
    assert not any("2019_Jan_Jun" in u for u in urls)
    assert (raw / "EIA930_BALANCE_2024_Jul_Dec.csv").read_bytes() == b"a,b"
    assert not list(raw.glob("*.part"))


def test_failed_eia_download_leaves_no_file(tmp_root, monkeypatch):
    monkeypatch.setattr(download.requests, "get", lambda url, **k: FakeResponse(status=500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        download.download_eia()
    assert not list((tmp_root / "data" / "raw").iterdir())


def test_weather_download_uses_local_time_and_retries_when_rate_limited(tmp_root, monkeypatch):
    calls, waits = [], []

    def get(url, params, timeout):
        calls.append(params)
        return FakeResponse(status=429) if len(calls) == 1 else FakeResponse(hourly=HOURLY)

    monkeypatch.setattr(download.requests, "get", get)
    monkeypatch.setattr(download.time, "sleep", waits.append)
    download.download_weather()
    cities = [(ba, name) for ba, cs in CITIES.items() for name, _, _ in cs]
    assert len(calls) == len(cities) + 1  # one retry
    assert waits[0] == 60
    assert calls[0]["timezone"] == "America/Los_Angeles"
    assert calls[0]["start_date"] == "2019-01-01" and calls[0]["end_date"] == "2024-12-31"
    raw = tmp_root / "data" / "raw"
    assert all((raw / city_file_name(ba, name)).exists() for ba, name in cities)

    calls.clear()
    download.download_weather()  # everything is there now
    assert calls == []
