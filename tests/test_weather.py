"""Design climate: Open-Meteo first, NASA POWER fallback, cached per location and day."""
import pytest

from core import weather


@pytest.fixture(autouse=True)
def fresh_cache():
    weather._design_climate_cached.cache_clear()
    yield
    weather._design_climate_cached.cache_clear()


POWER = {"header": {"fill_value": -999.0},
         "properties": {"parameter": {"T2M_MIN": {"20250101": -1.24, "20250102": 3.0, "20250103": -999.0},
                                      "T2M_MAX": {"20250101": 47.83, "20250102": 30.0},
                                      "WS10M_MAX": {"20250101": 14.95, "20250102": 5.0}}}}


def _fake(open_meteo_ok: bool, calls: list):
    def get_json(url, params, timeout):
        calls.append(url)
        if "open-meteo" in url:
            if not open_meteo_ok:
                raise ValueError("archive-api.open-meteo.com failed: Expecting value")
            return {"daily": {"temperature_2m_min": [-0.7, 5.0], "temperature_2m_max": [47.6, 30.0],
                              "wind_gusts_10m_max": [78.8, 20.0]}}
        return POWER
    return get_json


def test_open_meteo_used_when_available(monkeypatch):
    calls = []
    monkeypatch.setattr(weather, "_get_json", _fake(True, calls))
    c = weather.fetch_design_climate(24.69, 46.72)
    assert (c["tmin"], c["tmax"], c["max_wind_speed"]) == (-0.7, 47.6, 78.8)
    assert c["method"].startswith("Open-Meteo") and len(calls) == 1


def test_nasa_power_fallback_skips_fill_values_and_converts_wind(monkeypatch):
    calls = []
    monkeypatch.setattr(weather, "_get_json", _fake(False, calls))
    c = weather.fetch_design_climate(24.69, 46.72)
    assert (c["tmin"], c["tmax"]) == (-1.24, 47.83)          # -999 fill value ignored
    assert c["max_wind_speed"] == pytest.approx(14.95 * 3.6 * 1.5)  # m/s → km/h × gust factor
    assert c["method"].startswith("NASA POWER")


def test_result_cached_per_location(monkeypatch):
    calls = []
    monkeypatch.setattr(weather, "_get_json", _fake(True, calls))
    weather.fetch_design_climate(24.6901, 46.7199)
    weather.fetch_design_climate(24.69, 46.72)  # same rounded location
    assert len(calls) == 1


def test_both_sources_down_returns_none_with_reason(monkeypatch):
    def down(*a, **k):
        raise ValueError("service down")
    monkeypatch.setattr(weather, "_get_json", down)
    c = weather.fetch_design_climate(24.69, 46.72)
    assert c["tmin"] is None and "unavailable" in c["method"]
