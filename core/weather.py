"""
Site climate data.

Primary source: Open-Meteo (geocoding, current weather, ERA5 archive).
Fallback for the 10-year design climate: NASA POWER daily data. Open-Meteo's
archive returned empty responses from Streamlit Community Cloud's shared IPs
while working elsewhere, so the design climate must not depend on one service.

Results are cached per rounded location and day, so repeat visitors do not
re-query the APIs.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import requests

logger = logging.getLogger(__name__)

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
CURRENT_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"

ARCHIVE_DELAY_DAYS = 7          # ERA5 archive lags about a week
GUST_FACTOR = 1.5               # typical 3-s gust / daily max mean wind over open terrain
_RETRIES = 2


def _get_json(url: str, params: Dict[str, Any], timeout: int) -> Dict[str, Any]:
    """GET returning JSON, retried once; raises ValueError with the HTTP status on failure."""
    last: Optional[Exception] = None
    for _ in range(_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last = exc
    raise ValueError(f"{url.split('/')[2]} failed: {str(last)[:80]}")


def geocode_list(query: str, count: int = 5) -> List[Dict[str, Any]]:
    """Search for locations by name using Open-Meteo geocoding."""
    data = _get_json(GEOCODE_URL, {"name": query, "count": count, "language": "en", "format": "json"}, 10)
    return data.get("results", [])


def fetch_current_weather(lat: float, lon: float) -> Dict[str, Any]:
    """Current temperature (°C) and wind (km/h); None values if unavailable."""
    try:
        cw = _get_json(CURRENT_URL, {"latitude": lat, "longitude": lon, "current_weather": "true"}, 10)
        cw = cw.get("current_weather", {})
        return {"current_temp": cw.get("temperature"), "wind_speed": cw.get("windspeed"),
                "wind_direction": cw.get("winddirection")}
    except ValueError as exc:
        logger.warning("Current weather unavailable: %s", exc)
        return {"current_temp": None, "wind_speed": None, "wind_direction": None}


def fetch_current_temp(lat: float, lon: float) -> Optional[float]:
    return fetch_current_weather(lat, lon)["current_temp"]


def _period(years: int) -> Tuple[date, date]:
    end = date.today() - timedelta(days=ARCHIVE_DELAY_DAYS)
    return end - timedelta(days=round(years * 365.25)), end


def _from_open_meteo(lat: float, lon: float, start: date, end: date) -> Dict[str, Any]:
    data = _get_json(ARCHIVE_URL, {
        "latitude": lat, "longitude": lon, "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "temperature_2m_min,temperature_2m_max,wind_gusts_10m_max", "timezone": "auto",
    }, 30)
    daily = data.get("daily", {})
    t_min = [t for t in daily.get("temperature_2m_min", []) if t is not None]
    t_max = [t for t in daily.get("temperature_2m_max", []) if t is not None]
    gusts = [w for w in daily.get("wind_gusts_10m_max", []) if w is not None]
    if not t_min or not t_max:
        raise ValueError("Open-Meteo archive returned no temperatures")
    return {"tmin": min(t_min), "tmax": max(t_max), "max_wind_speed": max(gusts) if gusts else None,
            "source": "Open-Meteo ERA5 archive"}


def _from_nasa_power(lat: float, lon: float, start: date, end: date) -> Dict[str, Any]:
    data = _get_json(POWER_URL, {
        "parameters": "T2M_MIN,T2M_MAX,WS10M_MAX", "community": "RE", "latitude": lat, "longitude": lon,
        "start": start.strftime("%Y%m%d"), "end": end.strftime("%Y%m%d"), "format": "JSON",
    }, 60)
    params = data["properties"]["parameter"]
    fill = data.get("header", {}).get("fill_value", -999)

    def values(name: str) -> List[float]:
        return [v for v in params.get(name, {}).values() if v is not None and v != fill]

    t_min, t_max, wind = values("T2M_MIN"), values("T2M_MAX"), values("WS10M_MAX")
    if not t_min or not t_max:
        raise ValueError("NASA POWER returned no temperatures")
    # WS10M_MAX is the daily maximum wind speed in m/s, not a gust: convert to km/h
    # and apply a standard gust factor so the wind-load check is not understated.
    gust_kmh = max(wind) * 3.6 * GUST_FACTOR if wind else None
    return {"tmin": min(t_min), "tmax": max(t_max), "max_wind_speed": gust_kmh,
            "source": f"NASA POWER (gust = daily max wind × {GUST_FACTOR})"}


@lru_cache(maxsize=256)
def _design_climate_cached(lat: float, lon: float, years: int, day: date) -> Tuple[Tuple[str, Any], ...]:
    start, end = _period(years)
    errors = []
    for source in (_from_open_meteo, _from_nasa_power):
        try:
            result = source(lat, lon, start, end)
            result["method"] = f"{result.pop('source')}: {years}Y data ({start} to {end})"
            return tuple(result.items())
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
            logger.warning("Design climate source failed: %s", exc)
    raise ValueError("; ".join(errors))


def fetch_design_climate(lat: float, lon: float, years: int = 10) -> Dict[str, Any]:
    """
    10-year design climate: Tmin (overvoltage check), Tmax (derating, MPPT),
    max wind gust (wind screening). Falls back to NASA POWER if Open-Meteo fails.
    """
    try:
        return dict(_design_climate_cached(round(lat, 2), round(lon, 2), years, date.today()))
    except ValueError as exc:
        return {"tmin": None, "tmax": None, "max_wind_speed": None,
                "method": f"Climate data unavailable ({str(exc)[:80]})"}


def fetch_design_tmin(lat: float, lon: float, years: int = 10) -> Tuple[Optional[float], str]:
    """Legacy helper: (tmin, method_description)."""
    climate = fetch_design_climate(lat, lon, years)
    return climate["tmin"], climate["method"]


__all__ = ["geocode_list", "fetch_current_weather", "fetch_current_temp", "fetch_design_climate",
           "fetch_design_tmin"]
