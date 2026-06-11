"""
Fetch hourly load of the Unified Energy System of Russia from the
System Operator's public website (so-ups.ru).

The page «Генерация и потребление (час)» embeds each day's 24 hourly
values directly in HTML data-attributes, and accepts a date parameter:

    /functioning/ees/ees-indicators/ees-gen-consump-hour/
        ?tx_mscdugraph_pi[viewDate]=YYYY-MM-DD

* ``data-datay``  — generation, MW
* ``data-datay1`` — consumption (load), MW
* timestamps are Moscow time (Russia has no DST since 2014)

The site's robots.txt asks for a 0.5 s crawl delay — respected below.
Progress is cached incrementally to ``data/ru_load.csv``: the script
can be interrupted and re-run, already-downloaded days are skipped.

Run from the project root::

    python -m src.fetch_ru                     # 2021-01-01 .. yesterday
    python -m src.fetch_ru --start 2023-01-01  # custom range
"""

from __future__ import annotations

import argparse
import re
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "ru_load.csv"

BASE_URL = (
    "https://www.so-ups.ru/functioning/ees/ees-indicators/"
    "ees-gen-consump-hour/"
)
CRAWL_DELAY_S = 0.5  # per robots.txt
RETRIES = 3
USER_AGENT = (
    "Mozilla/5.0 (portfolio research script; respectful crawl, "
    "delay 0.5s per robots.txt)"
)

ROW_RE = re.compile(
    r'data-datax="([^"]+)"\s+data-datay="([^"]+)"\s+data-datay1="([^"]+)"'
)


def fetch_day(day: date) -> pd.DataFrame | None:
    """Return a 24-row frame (datetime, gen_mw, load_mw) or None."""
    qs = urllib.parse.urlencode({"tx_mscdugraph_pi[viewDate]": day.isoformat()})
    req = urllib.request.Request(
        f"{BASE_URL}?{qs}", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")

    m = ROW_RE.search(html)
    if not m:
        return None
    hours = m.group(1).split(",")
    gen = m.group(2).split(",")
    load = m.group(3).split(",")
    if not (len(hours) == len(gen) == len(load)) or len(hours) < 20:
        return None

    df = pd.DataFrame({
        "datetime": pd.to_datetime(hours),
        "gen_mw": pd.to_numeric(gen, errors="coerce"),
        "load_mw": pd.to_numeric(load, errors="coerce"),
    })
    # the page may return a different (latest) day for dates it lacks
    if df["datetime"].dt.date.iloc[0] != day:
        return None
    return df.dropna()


def load_cache() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_csv(CACHE, parse_dates=["datetime"])
    return pd.DataFrame(columns=["datetime", "gen_mw", "load_mw"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default=str(date.today() - timedelta(days=1)))
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)

    cached = load_cache()
    have_days = set(cached["datetime"].dt.date.unique()) if len(cached) else set()

    todo = [
        start + timedelta(days=i)
        for i in range((end - start).days + 1)
        if start + timedelta(days=i) not in have_days
    ]
    print(f"Range {start} .. {end}: {len(todo)} days to fetch "
          f"({len(have_days)} already cached)")

    CACHE.parent.mkdir(exist_ok=True)
    frames: list[pd.DataFrame] = [cached] if len(cached) else []
    fetched = failed = 0

    for i, day in enumerate(todo, 1):
        df = None
        for attempt in range(RETRIES):
            try:
                df = fetch_day(day)
                break
            except Exception:
                time.sleep(2.0 * (attempt + 1))
        if df is None:
            failed += 1
        else:
            frames.append(df)
            fetched += 1

        if i % 50 == 0 or i == len(todo):
            merged = (
                pd.concat(frames, ignore_index=True)
                .drop_duplicates(subset="datetime")
                .sort_values("datetime")
            )
            merged.to_csv(CACHE, index=False)
            print(f"  [{i}/{len(todo)}] ok={fetched} failed={failed} "
                  f"rows={len(merged)}")

        time.sleep(CRAWL_DELAY_S)

    print(f"\nDone: {fetched} days fetched, {failed} failed/missing")
    print(f"Cache -> {CACHE}")


if __name__ == "__main__":
    main()
