#!/usr/bin/env python3
"""
Replica of BofA's Global Breadth Rule (Michael Hartnett, "The Flow Show").

BofA has not published how it computes the rule. The settings below were worked out from
numbers it did publish (24 dated buy signals with their returns, and 19 readings);
`python gbr.py check` re-tests all of them against freshly downloaded data.

  universe : 44 MSCI country indices, one fixed list for the whole history
  reading  : (markets above both their 50- and 200-day averages - markets below both) / 44
  BUY      : the reading falls to -88% or lower (at least 39 more markets below than above)
  SELL     : the reading rises to +88% or higher
  prices   : MSCI price indices in USD, every weekday, simple averages including the day itself
  returns  : from the signal-day close; one "month" is 20 weekdays

A day counts only when all 44 markets have been published. MSCI releases about half of them
the same evening and the rest overnight, and a reading over half the markets is wrong.

Data: MSCI end-of-day levels (JSON endpoint behind msci.com's end-of-day search, daily from
1997) and Nasdaq closes from Yahoo Finance, with FRED as a fallback. Raw MSCI levels stay in
cache/ and are never published; data/ holds only derived figures for the page.

Usage:
  python gbr.py update          # download what is new, compute, export to data/
  python gbr.py update --full   # download everything again from 1997
  python gbr.py report          # compute and export from the cache only
  python gbr.py check           # compare with BofA's published numbers; exit code 1 on failure
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import os
import sys
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
DATA = ROOT / "data"

API = "https://app2.msci.com/products/service/index/indexmaster/getLevelDataForGraph"
START = "19970101"          # earliest date the endpoint serves
FAST, SLOW = 50, 200        # moving averages, in weekdays
THRESHOLD = 0.88
CLEAR_DAYS = 8              # a new signal needs this many days back inside the threshold ...
MIN_GAP = 15                # ... and this many weekdays since the previous signal
HORIZONS = (20, 40, 60, 80)  # BofA's 1, 2, 3 and 4 months
SINCE = "2001-01-01"        # BofA's signal table starts in 2001
MAX_SILENT = 3              # weekdays to wait for a market that has stopped publishing
MIN_MARKETS = 40            # ... provided at least this many others have moved on

# name: (MSCI index code, Chinese name, region)
MARKETS: dict[str, tuple[int, str, str]] = {
    "USA": (984000, "美国", "美洲"), "Canada": (912400, "加拿大", "美洲"),
    "Brazil": (907600, "巴西", "美洲"), "Mexico": (848400, "墨西哥", "美洲"),
    "Chile": (915200, "智利", "美洲"), "Colombia": (917000, "哥伦比亚", "美洲"),
    "Peru": (960400, "秘鲁", "美洲"),
    "Austria": (904000, "奥地利", "欧洲"), "Belgium": (905600, "比利时", "欧洲"),
    "Czech Republic": (920000, "捷克", "欧洲"), "Denmark": (920800, "丹麦", "欧洲"),
    "Finland": (924600, "芬兰", "欧洲"), "France": (925000, "法国", "欧洲"),
    "Germany": (928000, "德国", "欧洲"), "Greece": (930000, "希腊", "欧洲"),
    "Hungary": (934800, "匈牙利", "欧洲"), "Ireland": (937200, "爱尔兰", "欧洲"),
    "Italy": (938000, "意大利", "欧洲"), "Netherlands": (952800, "荷兰", "欧洲"),
    "Norway": (957800, "挪威", "欧洲"), "Poland": (961600, "波兰", "欧洲"),
    "Portugal": (962000, "葡萄牙", "欧洲"), "Spain": (972400, "西班牙", "欧洲"),
    "Sweden": (975200, "瑞典", "欧洲"), "Switzerland": (975600, "瑞士", "欧洲"),
    "Turkey": (979200, "土耳其", "欧洲"), "United Kingdom": (982600, "英国", "欧洲"),
    "Australia": (903600, "澳大利亚", "亚太"), "China": (302400, "中国", "亚太"),
    "Hong Kong": (934400, "中国香港", "亚太"), "India": (935600, "印度", "亚太"),
    "Indonesia": (105767, "印度尼西亚", "亚太"), "Japan": (939200, "日本", "亚太"),
    "Korea": (941000, "韩国", "亚太"), "Malaysia": (105768, "马来西亚", "亚太"),
    "New Zealand": (955400, "新西兰", "亚太"), "Philippines": (860800, "菲律宾", "亚太"),
    "Singapore": (998100, "新加坡", "亚太"), "Taiwan": (915800, "中国台湾", "亚太"),
    "Thailand": (105769, "泰国", "亚太"),
    "Egypt": (105766, "埃及", "中东和非洲"), "Israel": (300400, "以色列", "中东和非洲"),
    "Morocco": (105765, "摩洛哥", "中东和非洲"), "South Africa": (971000, "南非", "中东和非洲"),
}
N = len(MARKETS)
NEED = math.ceil(THRESHOLD * N - 1e-9)      # 39 of 44
ACWI = 892400
NASDAQ = {"IXIC": ("^IXIC", "NASDAQCOM"), "NDX": ("^NDX", "NASDAQ100")}
BENCH = ("ACWI", "IXIC", "NDX")

# ---------------------------------------------------------------- what BofA has published
# Buy signals and the ACWI return (%) 1, 2, 3 and 4 months later, from the table in the
# Flow Show of 2026-12-17. The 25th signal, 2026-12-15, is the one that note announced.
BOFA_BUYS: list[tuple[str, tuple[float, ...] | None]] = [
    ("2001-03-22", (11.4, 13.4, 7.4, 4.3)), ("2001-09-17", (4.2, 6.3, 8.8, 11.2)),
    ("2002-08-06", (1.5, -4.0, -0.9, 3.3)), ("2002-09-23", (6.6, 7.9, 8.3, 10.4)),
    ("2002-10-07", (13.5, 16.5, 10.6, 6.8)), ("2006-06-13", (6.4, 7.0, 10.8, 10.8)),
    ("2008-07-04", (-1.0, -2.3, -9.8, -38.3)), ("2008-08-08", (-7.1, -17.1, -30.9, -35.6)),
    ("2009-02-02", (-13.3, -3.1, 7.3, 16.7)), ("2010-05-24", (5.9, 2.8, 4.8, 9.4)),
    ("2011-08-08", (1.6, -6.3, 6.5, -1.3)), ("2011-11-21", (0.0, 6.1, 13.4, 14.2)),
    ("2011-12-13", (4.1, 10.8, 9.7, 13.8)), ("2012-06-01", (6.9, 8.0, 11.1, 15.6)),
    ("2013-06-24", (8.5, 7.1, 10.7, 12.0)), ("2014-12-17", (0.0, 3.1, 2.3, 6.2)),
    ("2015-08-24", (2.8, 6.3, 4.9, 2.4)), ("2016-01-07", (-1.6, 1.8, 5.4, 7.2)),
    ("2018-10-11", (2.1, -2.1, -8.4, 0.4)), ("2020-03-09", (-6.2, -0.7, 7.5, 8.6)),
    ("2022-05-09", (4.5, -3.7, 2.3, -0.4)), ("2022-06-13", (0.5, 7.2, 1.2, -5.6)),
    ("2022-09-22", (-2.8, 5.7, 5.7, 9.4)), ("2022-10-07", (3.1, 12.5, 7.5, 15.4)),
    ("2026-12-15", None),
]
# Readings: (publication date, reading in %, markets BofA divided by, source). Notes come out
# on Thursday and carry Wednesday's close. BofA divided by 45 until mid-2025, by 44 since.
BOFA_READINGS: list[tuple[str, float, int, str]] = [
    ("2022-06-30", -88.9, 45, "Flow Show"), ("2022-08-18", -4.4, 45, "Flow Show"),
    ("2023-01-26", 80.0, 45, "Flow Show"), ("2023-05-04", 46.7, 45, "Flow Show"),
    ("2023-06-29", 6.7, 45, "Flow Show"), ("2023-09-07", -37.8, 45, "Flow Show"),
    ("2023-10-12", -51.1, 45, "Flow Show"), ("2023-10-19", -62.2, 45, "Flow Show"),
    ("2024-11-28", -24.4, 45, "Flow Show"), ("2025-02-20", 46.7, 45, "Flow Show"),
    ("2025-07-10", 80, 45, "X 转述"), ("2025-07-17", 64, 45, "X 转述"),
    ("2026-01-29", 89, 44, "Bloomberg"), ("2026-03-26", -16, 44, "Substack"),
    ("2026-05-14", 54.5, 44, "Tickmill"), ("2026-08-27", 82, 44, "Investing.com"),
    ("2026-12-03", -50.0, 44, "Tickmill"), ("2026-12-10", -63.6, 44, "Tickmill"),
    ("2026-12-17", -90.9, 44, "Flow Show"),
]
# Why four readings differ, as far as it is known.
READING_NOTES = {
    "2022-08-18": "哥伦比亚离均线只有 0.14%",
    "2023-01-26": "印度尼西亚离均线只有 0.10%",
    "2025-07-17": "转述的 64% 等于只数站上两线的市场（29/45），不是净值",
    "2026-12-10": "原因没有证实。用周四先公布的 23 个市场加上周三的其余市场，恰好得到 −63.6%，可能是取数时间不同",
}
# Signal dates (of 25) on which other definitions cross 88%, measured on 2026-12-24.
ALTERNATIVES = [
    ("现在的算法", 25), ("均线不含当天", 23), ("50/190 日均线", 23), ("50/210 日均线", 21),
    ("ACWI 现有的 47 个市场", 18), ("只数跌破的，不减站上的", 16),
    ("旧版：当时的 ACWI 成分，只数跌破的", 13), ("指数移动平均", 11), ("本币计价", 7),
]
# `check` fails below these; they are what the settings above scored when this was written.
EXPECT = {"signals": 25, "readings": 15, "returns_mae": 0.05}

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "Mozilla/5.0 (compatible; breadth-research/2.0)"


# ------------------------------------------------------------------------------- download
def fetch_msci(code: int, start: str, end: str) -> pd.Series:
    params = dict(currency_symbol="USD", index_variant="STRD", start_date=start, end_date=end,
                  data_frequency="DAILY", index_codes=str(code))
    for attempt in range(4):
        try:
            r = SESSION.get(API, params=params, timeout=60)
            r.raise_for_status()
            js = r.json()
            if "indexes" not in js:
                raise ValueError(js.get("error_message", str(js)[:200]))
            rows = js["indexes"]["INDEX_LEVELS"]
            return pd.Series({pd.Timestamp(str(x["calc_date"])): float(x["level_eod"]) for x in rows},
                             dtype="float64").sort_index()
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise RuntimeError(f"MSCI {code}: {e}") from e
            time.sleep(2 * (attempt + 1))
    raise AssertionError


def cache_path(name: str) -> Path:
    return CACHE / f"{name.replace(' ', '_')}_usd.csv"


def load(name: str) -> pd.Series:
    return pd.read_csv(cache_path(name), index_col=0, parse_dates=True).iloc[:, 0].dropna()


def store(name: str, s: pd.Series) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    s = s[~s.index.duplicated(keep="last")].sort_index().rename(name)
    s.index.name = "date"
    s.to_csv(cache_path(name), header=True)


def refresh_msci(name: str, code: int, full: bool, today: dt.date) -> None:
    """Append new days. If MSCI restated the overlapping month, download the series again."""
    end = today.strftime("%Y%m%d")
    if full or not cache_path(name).exists():
        store(name, fetch_msci(code, START, end))
        return
    old = load(name)
    new = fetch_msci(code, (old.index[-1] - pd.Timedelta(days=30)).strftime("%Y%m%d"), end)
    both = pd.concat([old, new], axis=1, join="inner")
    if len(both) and ((both.iloc[:, 0] / both.iloc[:, 1] - 1).abs() > 1e-6).any():
        print(f"{name}: history was restated, downloading it again")
        store(name, fetch_msci(code, START, end))
        return
    store(name, pd.concat([old[old.index < new.index.min()] if len(new) else old, new]))


def msci_may_have_news(last_complete: pd.Timestamp, now: dt.datetime) -> bool:
    """MSCI starts publishing a weekday at about 20:00 UTC; before that there is nothing new."""
    due = last_complete + pd.offsets.BDay(1) + pd.Timedelta(hours=19, minutes=30)
    return pd.Timestamp(now).tz_localize(None) >= due


def fetch_nasdaq(key: str, start: str, sessions: pd.DatetimeIndex) -> pd.Series:
    """Daily closes from Yahoo. FRED fills sessions Yahoo leaves out, or all of them if it fails."""
    symbol, fred = NASDAQ[key]
    got = pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    try:
        import yfinance as yf
        df = yf.download(symbol, start=start, progress=False, auto_adjust=False, threads=False)["Close"]
        got = (df.iloc[:, 0] if isinstance(df, pd.DataFrame) else df).dropna()
        got.index = pd.to_datetime(got.index).tz_localize(None).normalize()
    except Exception as e:  # noqa: BLE001
        print(f"{key}: Yahoo failed ({e})")
    gaps = sessions[sessions >= start].difference(got.index)
    if len(gaps):
        try:    # FRED drops connections that pose as a browser, so requests keeps its own name
            r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred}&cosd={start}", timeout=20)
            r.raise_for_status()
            alt = pd.read_csv(StringIO(r.text), index_col=0, parse_dates=True, na_values=".").iloc[:, 0].dropna()
            print(f"{key}: FRED filled {len(gaps.intersection(alt.index))} of {len(gaps)} missing days")
            got = got.combine_first(alt) if len(got) else alt
        except Exception as e:  # noqa: BLE001
            print(f"{key}: FRED failed ({e})")
    if got.empty:
        raise RuntimeError(f"{key}: no source answered")
    return got.astype("float64")


def refresh_nasdaq(key: str, full: bool) -> None:
    old = None if full or not cache_path(key).exists() else load(key)
    start = "1996-01-01" if old is None else (old.index[-1] - pd.Timedelta(days=45)).strftime("%Y-%m-%d")
    usa = load("USA")
    try:
        new = fetch_nasdaq(key, start, usa.index[usa.pct_change().abs() > 1e-9])
    except Exception as e:  # noqa: BLE001
        if old is None:
            raise
        print(f"WARNING {e}; keeping the cached series")
        return
    # Bars fetched during a session hold a price, not a close, so recent days are always replaced.
    store(key, new if old is None else pd.concat([old[old.index < new.index.min()], new]))


def update(full: bool = False) -> None:
    now = dt.datetime.now(dt.timezone.utc)
    have = all(cache_path(n).exists() for n in [*MARKETS, "ACWI"])
    if have and not full and not msci_may_have_news(last_final_day(panel())[0], now):
        print("MSCI has nothing new yet")
    else:
        jobs = {**{n: m[0] for n, m in MARKETS.items()}, "ACWI": ACWI}

        def one(name: str) -> str | None:
            try:
                refresh_msci(name, jobs[name], full, now.date())
                return None
            except Exception as e:  # noqa: BLE001  one failure must not lose the other markets
                return f"{name}: {e}"
        with cf.ThreadPoolExecutor(max_workers=6) as ex:
            failed = [f for f in ex.map(one, jobs) if f]
        for f in failed:
            print("WARNING", f)
        missing = [n for n in jobs if not cache_path(n).exists()]
        if missing:
            raise SystemExit(f"no data at all for: {', '.join(missing)}")
        print(f"MSCI: refreshed {len(jobs) - len(failed)} of {len(jobs)} series")
    for key in NASDAQ:
        refresh_nasdaq(key, full)


# -------------------------------------------------------------------------------- compute
def panel() -> pd.DataFrame:
    """Raw levels, one column per market, NaN where a market has not been published."""
    return pd.DataFrame({n: load(n) for n in MARKETS}).sort_index()


def last_final_day(px: pd.DataFrame) -> tuple[pd.Timestamp, list[str]]:
    """The last day that counts, and any market no longer waited for.

    A day is final once every market has been published. A market that stays silent for more
    than MAX_SILENT weekdays while at least MIN_MARKETS others go on is no longer waited for:
    its last level is carried forward, and the page names it.
    """
    pos = pd.Series({c: px.index.get_loc(px[c].last_valid_index()) for c in px})
    moved_on = np.flatnonzero((px.notna().sum(axis=1) >= MIN_MARKETS).to_numpy())[-1]
    silent = list(pos.index[moved_on - pos > MAX_SILENT])
    waited = px.drop(columns=silent)
    return px.index[waited.notna().all(axis=1)][-1], silent


def states(px: pd.DataFrame) -> pd.DataFrame:
    """+1 above both averages, -1 below both, 0 in between, NaN before 200 days of history."""
    fast = px.rolling(FAST, min_periods=FAST).mean()
    slow = px.rolling(SLOW, min_periods=SLOW).mean()
    st = ((px > fast) & (px > slow)).astype("int8") - ((px < fast) & (px < slow)).astype("int8")
    return st.where(slow.notna())


def reading(st: pd.DataFrame) -> pd.DataFrame:
    st = st.dropna()
    out = pd.DataFrame({"below": (st == -1).sum(axis=1), "above": (st == 1).sum(axis=1)})
    out["net"] = (out.above - out.below) / st.shape[1]
    return out


def crossings(level: pd.Series) -> pd.Series:
    """Days on which `level` reaches the threshold from below it."""
    hit = level >= THRESHOLD - 1e-12
    return hit & ~hit.shift(1, fill_value=False)


def rule_signals(level: pd.Series) -> list[pd.Timestamp]:
    """Crossings that count as new signals.

    BofA does not say when a repeat counts. CLEAR_DAYS and MIN_GAP were fitted to its list:
    they return 23 of its 25 dates and no other date. The two they skip, 2002-10-07 and
    2022-10-07, came 10 and 11 weekdays after the signal before them.
    """
    cross = crossings(level).to_numpy()
    out, last, clear = [], -10**9, 10**9
    for i, v in enumerate(level.to_numpy()):
        if v >= THRESHOLD - 1e-12:
            if cross[i] and clear >= CLEAR_DAYS and i - last >= MIN_GAP:
                out.append(level.index[i])
                last = i
            clear = 0
        else:
            clear += 1
    return out


def all_signals(read: pd.DataFrame) -> pd.DataFrame:
    """BofA's own buy dates while its list covers them; the rule before, after and for sells."""
    official = [pd.Timestamp(d) for d, _ in BOFA_BUYS]
    buys = [(d, "buy", False) for d in rule_signals(-read.net) if d < pd.Timestamp(SINCE) or d > official[-1]]
    buys += [(d, "buy", True) for d in official if d in read.index]
    sells = [(d, "sell", False) for d in rule_signals(read.net)]
    return pd.DataFrame(sorted(buys + sells), columns=["date", "side", "official"])


def benchmarks(days: pd.DatetimeIndex, usa: pd.Series) -> pd.DataFrame:
    """Index closes on the weekday calendar.

    On US holidays the last close stands. A day on which MSCI USA moved but the Nasdaq series
    has no value is missing data, not a holiday, and stays empty.
    """
    out = pd.DataFrame({"ACWI": load("ACWI").reindex(days)})
    traded = usa.reindex(days).pct_change().abs() > 1e-9
    for key in NASDAQ:
        s = load(key)
        s = s[s.index <= days[-1]]
        filled = s.reindex(days.union(s.index)).ffill().reindex(days)
        out[key] = filled.where(~(traded & ~days.isin(s.index) & (days > s.index[0])))
    return out


def forward(s: pd.Series, i: int, h: int) -> float | None:
    if i + h >= len(s) or np.isnan(s.iat[i]) or np.isnan(s.iat[i + h]):
        return None
    return float(s.iat[i + h] / s.iat[i] - 1)


def signal_rows(sig: pd.DataFrame, read: pd.DataFrame, bench: pd.DataFrame) -> list[dict]:
    rows = []
    for r in sig.itertuples():
        i = bench.index.get_loc(r.date)
        row = {"date": f"{r.date:%Y-%m-%d}", "side": r.side, "official": bool(r.official),
               "below": int(read.below[r.date]), "above": int(read.above[r.date]),
               "net": rnd(read.net[r.date]), "age": len(bench) - 1 - i}
        for k in BENCH:
            s = bench[k]
            window = s.iloc[i: i + HORIZONS[-1] + 1] / s.iat[i] - 1
            row[k] = {"r": [rnd(forward(s, i, h)) for h in HORIZONS],
                      "worst": rnd(window.min()), "since": rnd(s.dropna().iat[-1] / s.iat[i] - 1)}
        rows.append(row)
    return rows


def statistics(sig: pd.DataFrame, bench: pd.DataFrame) -> list[dict]:
    """Average and share of gains after a signal, against any day since 2001.

    `luck` is how often the same set of signals, slid as a block to every other start date,
    does at least as well. Sliding keeps the clustering that makes signals less than independent.
    """
    out, first = [], int(bench.index.searchsorted(pd.Timestamp(SINCE)))
    for k in BENCH:
        s = bench[k].ffill().to_numpy()
        for side in ("buy", "sell"):
            pos = np.array([bench.index.get_loc(d) for d in sig.date[(sig.side == side) & (sig.date >= SINCE)]])
            for h in HORIZONS:
                fwd = s[first + h:] / s[first:-h] - 1
                at = pos[pos + h < len(s)] - first
                got = fwd[at]
                slid = np.array([[f.mean(), (f >= 0).mean()] for f in
                                 (fwd[(at + j) % len(fwd)] for j in range(len(fwd)))])
                out.append({"bench": k, "side": side, "h": h, "n": len(got),
                            "avg": rnd(got.mean()), "median": rnd(np.median(got)), "up": int((got >= 0).sum()),
                            "any_avg": rnd(fwd.mean()), "any_up": rnd((fwd >= 0).mean()),
                            "luck_avg": rnd((slid[:, 0] >= got.mean() - 1e-12).mean(), 3),
                            "luck_up": rnd((slid[:, 1] >= (got >= 0).mean() - 1e-12).mean(), 3)})
    return out


def flip_levels(px: pd.DataFrame) -> pd.DataFrame:
    """For the next day: the moves (from the last close) at which a market changes state.

    A close p tomorrow is below its average (49 past closes and p itself) exactly when it is
    below the mean of those 49 closes, so the switching points can be known today.
    """
    fast, slow = px.iloc[-(FAST - 1):].mean(), px.iloc[-(SLOW - 1):].mean()
    last = px.iloc[-1]
    return pd.DataFrame({"lo": np.minimum(fast, slow) / last - 1, "hi": np.maximum(fast, slow) / last - 1})


def market_rows(px: pd.DataFrame, st: pd.DataFrame) -> list[dict]:
    fast, slow, flip = px.iloc[-FAST:].mean(), px.iloc[-SLOW:].mean(), flip_levels(px)
    rows = []
    for name, (_, zh, region) in MARKETS.items():
        s = st[name].to_numpy()
        run = int(np.argmax(s[::-1] != s[-1])) if (s != s[-1]).any() else len(s)
        rows.append({"en": name, "name": zh, "region": region, "state": int(s[-1]), "days": run,
                     "vs50": rnd(px[name].iat[-1] / fast[name] - 1), "vs200": rnd(px[name].iat[-1] / slow[name] - 1),
                     "lo": rnd(flip.lo[name], 5), "hi": rnd(flip.hi[name], 5)})
    return sorted(rows, key=lambda r: (r["state"], -r["lo"]))


def check(read: pd.DataFrame, bench: pd.DataFrame) -> dict:
    """Compare the replica with everything BofA has published."""
    cross = crossings(-read.net)
    dates = [pd.Timestamp(d) for d, _ in BOFA_BUYS]
    hits = [d for d in dates if d in cross.index and cross[d]]
    rule = [d for d in rule_signals(-read.net) if pd.Timestamp(SINCE) <= d <= dates[-1]]
    errs = []
    for d, table in BOFA_BUYS:
        if table:
            i = bench.index.get_loc(pd.Timestamp(d))
            errs += [abs(forward(bench.ACWI, i, h) * 100 - v) for h, v in zip(HORIZONS, table)]
    rows = []
    for d, value, n, source in BOFA_READINGS:
        day = pd.Timestamp(d) - pd.Timedelta(days=(pd.Timestamp(d).weekday() - 2) % 7)
        theirs, ours = round(value * n / 100), int(read.above[day] - read.below[day])
        rows.append({"date": d, "close": f"{day:%Y-%m-%d}", "bofa": value, "of": n, "bofa_net": theirs,
                     "ours_net": ours, "ours": rnd(ours / n), "source": source, "note": READING_NOTES.get(d)})
    exact = sum(r["bofa_net"] == r["ours_net"] for r in rows)
    return {"signals": len(hits), "signals_of": len(dates), "readings": exact, "readings_of": len(rows),
            "returns_mae": rnd(float(np.mean(errs)), 3), "returns_n": len(errs),
            "rule_found": len(set(rule) & set(dates)), "rule_extra": len(set(rule) - set(dates)),
            "crossings": int(cross.loc[SINCE:].sum()), "rows": rows,
            "ok": bool(len(hits) >= EXPECT["signals"] and exact >= EXPECT["readings"]
                       and np.mean(errs) <= EXPECT["returns_mae"])}


def run() -> dict:
    raw = panel()
    final, silent = last_final_day(raw)
    px = raw.loc[:final].ffill()
    st = states(px)
    read = reading(st)
    bench = benchmarks(px.index, px["USA"]).reindex(read.index)
    sig = all_signals(read)
    rows = signal_rows(sig, read, bench)
    ck = check(read, bench)

    def at(k: int) -> dict:
        r = read.iloc[-1 - k]
        return {"date": f"{read.index[-1 - k]:%Y-%m-%d}", "below": int(r.below), "above": int(r.above), "net": rnd(r.net)}
    latest = {**at(0), "n": N, "need": NEED, "threshold": THRESHOLD, "prev": at(1), "week_ago": at(5),
              "silent": [MARKETS[m][1] for m in silent],
              "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
              "auto": os.environ.get("GITHUB_ACTIONS") == "true"}
    daily = read[["below", "above"]].join(bench[list(NASDAQ)].round(2))
    return {"latest": latest, "markets": market_rows(px, st), "signals": rows,
            "stats": statistics(sig, bench), "check": ck, "daily": daily}


# --------------------------------------------------------------------------------- export
def rnd(x, digits: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), digits)


def dump(obj: dict) -> str:
    """JSON with one record per line, so a daily update is a small diff."""
    parts = []
    for k, v in obj.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            body = "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in v) + "\n]"
        else:
            body = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        parts.append(f"{json.dumps(k)}:{body}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def export(res: dict) -> None:
    DATA.mkdir(exist_ok=True)
    res["daily"].to_csv(DATA / "daily.csv", index_label="date", date_format="%Y-%m-%d")
    ck = dict(res["check"])
    site = {"latest": res["latest"], "markets": res["markets"], "signals": res["signals"],
            "stats": res["stats"], "readings": ck.pop("rows"), "check": ck,
            "alternatives": [{"name": a, "hits": h} for a, h in ALTERNATIVES]}
    (DATA / "site.json").write_text(dump(site), encoding="utf-8")


def summary(res: dict) -> None:
    x, c = res["latest"], res["check"]
    print(f"{x['date']}: {x['below']} below both, {x['above']} above both, net {x['net']:+.1%} "
          f"(a week earlier {x['week_ago']['net']:+.1%}); a buy needs net -{x['need']}/{x['n']}")
    print(f"check {'passed' if c['ok'] else 'FAILED'}: {c['signals']}/{c['signals_of']} signal dates, "
          f"{c['readings']}/{c['readings_of']} readings, returns off by {c['returns_mae']} pp on average; "
          f"the rule alone finds {c['rule_found']} and adds {c['rule_extra']}")
    if x["silent"]:
        print("WARNING carried forward, not published lately:", ", ".join(x["silent"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="BofA Global Breadth Rule, replicated")
    ap.add_argument("cmd", choices=["update", "report", "check"])
    ap.add_argument("--full", action="store_true", help="download everything again from 1997")
    a = ap.parse_args(argv)
    if a.cmd == "update":
        update(a.full)
    res = run()
    if a.cmd != "check":
        export(res)
    summary(res)
    return int(a.cmd == "check" and not res["check"]["ok"])


if __name__ == "__main__":
    sys.exit(main())
