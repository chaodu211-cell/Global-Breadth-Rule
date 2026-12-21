#!/usr/bin/env python3
"""
Replica of BofA's (Michael Hartnett, "The Flow Show") Global Breadth Rule.

Rule, as reported from BofA's notes:
  universe : the country indices of MSCI ACWI (23 DM + 24 EM = 47 today)
  BUY      : > 88% of them trade below BOTH their 50-day and 200-day moving averages
  SELL     : > 88% of them trade above BOTH moving averages
Choices made here (checked against BofA's published readings, see VALIDATION below):
  * MSCI price indices in USD (local-currency indices do not match BofA's readings)
  * simple moving averages of daily closes, current day included
  * point-in-time ACWI membership (countries count only while they were in ACWI)
  * a new signal needs the reading to have fallen back below 80% since the previous one
  * forward returns: MSCI ACWI price index (USD), Nasdaq Composite and Nasdaq-100, calendar months

Data: MSCI end-of-day index levels from the public JSON endpoint behind msci.com's
end-of-day data search; daily history starts 1997-01-01. Nasdaq Composite (^IXIC) and
Nasdaq-100 (^NDX) from Yahoo Finance (yfinance), with FRED as a fallback.
Raw data is cached in cache/ (not published); the site's JSON goes to data/.

Usage:
  python gbr.py update          # download / refresh data, then compute and export
  python gbr.py update --full   # re-download everything from 1997
  python gbr.py report          # compute and export from cached data only
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "cache"
OUT = ROOT / "data"
NASDAQ = {"IXIC": ("^IXIC", "NASDAQCOM", "纳斯达克综合指数"),
          "NDX": ("^NDX", "NASDAQ100", "纳斯达克100指数")}

API = "https://app2.msci.com/products/service/index/indexmaster/getLevelDataForGraph"
START = "19970101"            # earliest date the endpoint serves
THRESHOLD = 0.88              # signal level
RESET = 0.80                  # reading must drop below this before a new signal counts
MA_FAST, MA_SLOW = 50, 200

# name: (MSCI index code, Chinese name, market). Codes come from the MSCI end-of-day search.
COUNTRIES: dict[str, tuple[int, str, str]] = {
    "Australia": (903600, "澳大利亚", "DM"), "Austria": (904000, "奥地利", "DM"),
    "Belgium": (905600, "比利时", "DM"), "Canada": (912400, "加拿大", "DM"),
    "Denmark": (920800, "丹麦", "DM"), "Finland": (924600, "芬兰", "DM"),
    "France": (925000, "法国", "DM"), "Germany": (928000, "德国", "DM"),
    "Hong Kong": (934400, "中国香港", "DM"), "Ireland": (937200, "爱尔兰", "DM"),
    "Israel": (300400, "以色列", "DM"), "Italy": (938000, "意大利", "DM"),
    "Japan": (939200, "日本", "DM"), "Netherlands": (952800, "荷兰", "DM"),
    "New Zealand": (955400, "新西兰", "DM"), "Norway": (957800, "挪威", "DM"),
    "Portugal": (962000, "葡萄牙", "DM"), "Singapore": (998100, "新加坡", "DM"),
    "Spain": (972400, "西班牙", "DM"), "Sweden": (975200, "瑞典", "DM"),
    "Switzerland": (975600, "瑞士", "DM"), "United Kingdom": (982600, "英国", "DM"),
    "USA": (984000, "美国", "DM"),
    "Brazil": (907600, "巴西", "EM"), "Chile": (915200, "智利", "EM"),
    "China": (302400, "中国", "EM"), "Colombia": (917000, "哥伦比亚", "EM"),
    "Czech Republic": (920000, "捷克", "EM"), "Egypt": (105766, "埃及", "EM"),
    "Greece": (930000, "希腊", "EM"), "Hungary": (934800, "匈牙利", "EM"),
    "India": (935600, "印度", "EM"), "Indonesia": (105767, "印度尼西亚", "EM"),
    "Korea": (941000, "韩国", "EM"), "Kuwait": (133713, "科威特", "EM"),
    "Malaysia": (105768, "马来西亚", "EM"), "Mexico": (848400, "墨西哥", "EM"),
    "Peru": (960400, "秘鲁", "EM"), "Philippines": (860800, "菲律宾", "EM"),
    "Poland": (961600, "波兰", "EM"), "Qatar": (133715, "卡塔尔", "EM"),
    "Saudi Arabia": (705405, "沙特阿拉伯", "EM"), "South Africa": (971000, "南非", "EM"),
    "Taiwan": (915800, "中国台湾", "EM"), "Thailand": (105769, "泰国", "EM"),
    "Turkey": (979200, "土耳其", "EM"), "UAE": (133717, "阿联酋", "EM"),
    # former ACWI members, counted only while they were in the index
    "Argentina": (903200, "阿根廷", "former"), "Pakistan": (958600, "巴基斯坦", "former"),
    "Jordan": (940000, "约旦", "former"), "Morocco": (105765, "摩洛哥", "former"),
    "Sri Lanka": (914400, "斯里兰卡", "former"),
    # MSCI no longer serves MSCI Russia; MSCI EM Eastern Europe (Russia ~60-70% of it) stands in
    "Russia": (303000, "俄罗斯", "former"),
}
ACWI = ("ACWI", 892400)

# Point-in-time ACWI membership, [start, end) with None = open; semi-annual review dates.
# Countries not listed were members for the whole sample.
MEMBERSHIP: dict[str, list[tuple[str | None, str | None]]] = {
    "Egypt": [("2001-06-01", None)],
    "Morocco": [("2001-06-01", "2013-11-26")],
    "Sri Lanka": [(None, "2001-06-01")],
    "Jordan": [(None, "2008-12-01")],
    "Pakistan": [(None, "2009-01-01"), ("2017-06-01", "2021-12-01")],
    "Argentina": [(None, "2009-06-01"), ("2019-05-29", "2021-12-01")],
    "Qatar": [("2014-06-02", None)],
    "UAE": [("2014-06-02", None)],
    "Saudi Arabia": [("2019-05-29", None)],
    "Kuwait": [("2020-12-01", None)],
    "Russia": [(None, "2022-03-10")],
}

# BofA's readings and signal dates as reported in the press (Bloomberg, Investing.com/Yahoo,
# HedgeFundAlpha, Substack summaries of the Flow Show). Used only to check the replica.
VALIDATION = [
    # (date, side, kind, what BofA reported, BofA value or None); kind: signal / reading / both
    ("2008-07-04", "buy", "signal", "买入信号", None),
    ("2008-08-08", "buy", "signal", "买入信号", None),
    ("2009-02-02", "buy", "signal", "2009年2月买入信号（日期由“其后1个月ACWI跌13.3%”反推）", None),
    ("2013-06-24", "buy", "both", "45个市场中43个超卖（2013-06-26报道）", 43 / 45),
    ("2022-05-09", "buy", "signal", "买入信号", None),
    ("2022-06-13", "buy", "signal", "买入信号", None),
    ("2022-09-22", "buy", "signal", "买入信号", None),
    ("2022-10-07", "buy", "signal", "买入信号（2022年第4次）", None),
    ("2026-01-28", "sell", "both", "约89%站上两条均线，触发卖出信号（1月28日当周）", 0.89),
    ("2026-12-08", "buy", "reading", "前一周读数64%", 0.64),
    ("2026-12-15", "buy", "both", "周二触发买入信号，读数91%", 0.91),
]
# BofA's own statistics for its buy signals, as quoted in Dec-2026 coverage of the Flow Show
BOFA_STATS = {"n": 24, "hit1m": 0.75, "avg1m": 0.021, "hit4m": 0.79, "avg4m": 0.04}
SIDE = {"buy": "买入", "sell": "卖出"}
STATE = {"below": "跌破两线", "above": "站上两线", "mixed": "一上一下"}

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (compatible; breadth-research/1.0)"})


# ------------------------------------------------------------------------------ download
def fetch(code: int, start: str, end: str) -> pd.Series:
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
    return RAW / f"{name.replace(' ', '_')}_usd.csv"


def update_one(name: str, code: int, full: bool) -> int:
    path = cache_path(name)
    old, start = None, START
    if path.exists() and not full:
        old = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        if len(old):
            start = (old.index[-1] - pd.Timedelta(days=14)).strftime("%Y%m%d")
    new = fetch(code, start, dt.date.today().strftime("%Y%m%d"))
    if old is not None and len(old):
        new = pd.concat([old[old.index < new.index.min()] if len(new) else old, new])
    new = new[~new.index.duplicated(keep="last")].sort_index()
    new.name = name
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, header=True)
    return len(new)


def update_all(full: bool = False) -> None:
    jobs = [(n, c[0]) for n, c in COUNTRIES.items()] + [ACWI]

    def job(j):
        try:
            update_one(j[0], j[1], full)
            return None
        except Exception as e:  # noqa: BLE001  keep going; a stale series is better than none
            return j[0], str(e)
    with cf.ThreadPoolExecutor(max_workers=6) as ex:
        failed = [f for f in ex.map(job, jobs) if f]
    for name, err in failed:
        print(f"WARNING {name}: {err}")
    missing = [n for n, _ in failed if not cache_path(n).exists()]
    if missing:
        raise SystemExit(f"no data at all for: {', '.join(missing)}")
    print(f"updated {len(jobs) - len(failed)}/{len(jobs)} MSCI series")
    update_nasdaq()


def fetch_nasdaq(key: str) -> pd.Series:
    yf_sym, fred_id, _ = NASDAQ[key]
    try:
        import yfinance as yf
        df = yf.download(yf_sym, start="1996-01-01", progress=False, auto_adjust=False, threads=False)
        s = df["Close"]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        s = s.dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        if len(s) > 1000:
            return s
        raise RuntimeError("short series")
    except Exception as e:  # noqa: BLE001
        print(f"yfinance {yf_sym} failed ({e}); trying FRED")
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}", timeout=60,
                     headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    from io import StringIO
    df = pd.read_csv(StringIO(r.text), index_col=0, parse_dates=True, na_values=".")
    return df.iloc[:, 0].dropna()


def update_nasdaq() -> None:
    for key in NASDAQ:
        path = cache_path(key)
        try:
            new = fetch_nasdaq(key)
        except Exception as e:  # noqa: BLE001
            if path.exists():
                print(f"{key}: download failed ({e}); keeping cached data")
                continue
            raise
        new.name = key
        new.to_csv(path, header=True)
        print(f"{key}: {len(new)} rows to {new.index[-1].date()}")


def load(name: str) -> pd.Series:
    return pd.read_csv(cache_path(name), index_col=0, parse_dates=True).iloc[:, 0]


# ------------------------------------------------------------------------------- compute
def membership(index: pd.DatetimeIndex, names: list[str]) -> pd.DataFrame:
    m = pd.DataFrame(True, index=index, columns=names)
    for name, spans in MEMBERSHIP.items():
        if name not in m:
            continue
        col = np.zeros(len(index), dtype=bool)
        for a, b in spans:
            lo = pd.Timestamp(a) if a else index[0]
            hi = pd.Timestamp(b) if b else index[-1] + pd.Timedelta(days=1)
            col |= (index >= lo) & (index < hi)
        m[name] = col
    return m


def compute(px: pd.DataFrame):
    ma_f = px.rolling(MA_FAST, min_periods=MA_FAST).mean()
    ma_s = px.rolling(MA_SLOW, min_periods=MA_SLOW).mean()
    valid = ma_s.notna() & px.notna() & membership(px.index, list(px.columns))
    below = (px < ma_f) & (px < ma_s) & valid
    above = (px > ma_f) & (px > ma_s) & valid
    b = pd.DataFrame({"n": valid.sum(axis=1), "n_below": below.sum(axis=1), "n_above": above.sum(axis=1)})
    b = b[b.n >= 20]
    b["pct_below"] = b.n_below / b.n
    b["pct_above"] = b.n_above / b.n
    return b, ma_f, ma_s, valid


def signals(reading: pd.Series) -> list[pd.Timestamp]:
    out, armed = [], True
    for d, v in reading.items():
        if not armed and v < RESET:
            armed = True
        if armed and v > THRESHOLD:
            out.append(d)
            armed = False
    return out


def level_at(s: pd.Series, d: pd.Timestamp) -> float | None:
    if d > s.index[-1]:
        return None
    return float(s.loc[:d].iloc[-1])


def fwd(acwi: pd.Series, d: pd.Timestamp, months: int) -> float | None:
    end = d + pd.DateOffset(months=months)
    v0, v1 = level_at(acwi, d), level_at(acwi, end)
    return None if v1 is None else v1 / v0 - 1


def max_dd(acwi: pd.Series, d: pd.Timestamp, months: int = 4) -> float:
    w = acwi.loc[d: d + pd.DateOffset(months=months)]
    return float(w.min() / w.iloc[0] - 1)


def r4(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def run() -> dict:
    px = pd.DataFrame({n: load(n) for n in COUNTRIES}).sort_index()
    acwi = load("ACWI")
    bench = {"ACWI": acwi, **{k: load(k) for k in NASDAQ}}
    b, ma_f, ma_s, valid = compute(px)
    for k in NASDAQ:
        s = bench[k]
        b[k.lower()] = s.reindex(b.index.union(s.index)).ffill().reindex(b.index)

    sig_rows = []
    for side, col, count in (("buy", "pct_below", "n_below"), ("sell", "pct_above", "n_above")):
        for d in signals(b[col]):
            row = {"side": SIDE[side], "date": d.strftime("%Y-%m-%d"), "reading": r4(b.at[d, col]),
                   "count": int(b.at[d, count]), "n": int(b.at[d, "n"])}
            for k, s in bench.items():
                r1, r4m = fwd(s, d, 1), fwd(s, d, 4)
                row.update({f"{k}_r1m": r4(r1), f"{k}_r4m": r4(r4m), f"{k}_dd4m": r4(max_dd(s, d))})
            row["complete_1m"] = row["ACWI_r1m"] is not None
            row["complete_4m"] = row["ACWI_r4m"] is not None
            sig_rows.append(row)
    sig = pd.DataFrame(sig_rows).sort_values("date").reset_index(drop=True)

    last = b.index[-1]
    members = valid.loc[last]
    country_rows = []
    for c in px.columns:
        if not members[c]:
            continue
        p, f, s = px.at[last, c], ma_f.at[last, c], ma_s.at[last, c]
        state = STATE["below" if (p < f and p < s) else "above" if (p > f and p > s) else "mixed"]
        country_rows.append({"country": COUNTRIES[c][1], "country_en": c,
                             "market": "发达" if COUNTRIES[c][2] == "DM" else "新兴",
                             "vs50": r4(p / f - 1), "vs200": r4(p / s - 1), "state": state})
    countries = pd.DataFrame(country_rows).sort_values("vs200").reset_index(drop=True)

    week_ago = b.index[b.index <= last - pd.Timedelta(days=7)][-1]
    n, nb, na = int(b.n.iloc[-1]), int(b.n_below.iloc[-1]), int(b.n_above.iloc[-1])
    need = math.floor(THRESHOLD * n) + 1
    buys = sig[sig.side == SIDE["buy"]]
    sells = sig[sig.side == SIDE["sell"]]
    latest = [{
        "as_of": last.strftime("%Y-%m-%d"), "n": n, "n_below": nb, "n_above": na,
        "pct_below": round(nb / n, 6), "pct_above": round(na / n, 6),
        "week_ago": week_ago.strftime("%Y-%m-%d"), "pct_below_week_ago": r4(b.pct_below.loc[week_ago]),
        "chg_week": r4(nb / n - b.pct_below.loc[week_ago]),
        "need_count": need, "gap_buy": max(0, need - nb), "gap_sell": max(0, need - na),
        "last_buy": buys.date.iloc[-1] if len(buys) else None,
        "last_sell": sells.date.iloc[-1] if len(sells) else None,
        "zone": "buy" if nb / n > THRESHOLD else "sell" if na / n > THRESHOLD else "none",
    }]

    val_rows = []
    sig_dates = {k: pd.to_datetime(sig[sig.side == v].date).tolist() for k, v in SIDE.items()}
    bdays = b.index
    for d, side, kind, what, bofa in VALIDATION:
        d0 = pd.Timestamp(d)
        col = "pct_below" if side == "buy" else "pct_above"
        cnt = "n_below" if side == "buy" else "n_above"
        dd = bdays[bdays <= d0][-1]
        row = {"date": d, "side": SIDE[side], "bofa": what, "bofa_value": bofa,
               "replica_value": r4(b.at[dd, col]), "replica_count": f"{int(b.at[dd, cnt])}/{int(b.at[dd, 'n'])}",
               "replica_signal": None, "lag_days": None}
        if kind in ("signal", "both"):
            near = min(sig_dates[side], key=lambda x: abs((x - d0).days))
            if abs((near - d0).days) <= 31:
                lag = int(((bdays > min(near, dd)) & (bdays <= max(near, dd))).sum())
                row["replica_signal"] = near.strftime("%Y-%m-%d")
                row["lag_days"] = lag if near >= dd else -lag
        val_rows.append(row)
    validation = pd.DataFrame(val_rows)

    def summarize(group, kind, bk, r1, r4m):
        return {"bench": bk, "kind": kind, "group": group, "n": int(len(r1)),
                "hit1m": r4((r1 >= 0).mean()), "avg1m": r4(r1.mean()),
                "hit4m": r4((r4m >= 0).mean()), "avg4m": r4(r4m.mean())}
    stats = []
    for bk, s in bench.items():
        for k, v in SIDE.items():
            x = sig[(sig.side == v) & (sig.date >= "2001-01-01")]
            g = summarize(f"复刻版{v}信号", k, bk, x[f"{bk}_r1m"].dropna(), x[f"{bk}_r4m"].dropna())
            g["n"] = int(len(x))
            stats.append(g)
        days = s.loc["2001-01-01":].index
        base1 = pd.Series([fwd(s, d, 1) for d in days], index=days).dropna()
        base4 = pd.Series([fwd(s, d, 4) for d in days], index=days).dropna()
        stats.append(summarize("任意交易日（基准）", "base", bk, base1, base4))
    stats.append({"bench": "ACWI", "kind": "bofa", "group": "美银公布的买入信号", **BOFA_STATS})
    stats = pd.DataFrame(stats)

    daily = b.reset_index().rename(columns={"index": "date"})
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    for c in ("pct_below", "pct_above"):
        daily[c] = daily[c].round(4)
    for k in NASDAQ:
        daily[k.lower()] = daily[k.lower()].round(2)
    daily = daily[["date", "n", "n_below", "n_above", "pct_below", "pct_above", "ixic", "ndx"]]
    return {"breadth": daily, "signals": sig, "countries": countries, "latest": pd.DataFrame(latest),
            "validation": validation, "stats": stats}


# -------------------------------------------------------------------------------- export
def export(res: dict) -> None:
    OUT.mkdir(exist_ok=True)
    as_of = res["latest"].as_of.iloc[0]
    for name, df in res.items():
        rows = json.loads(df.to_json(orient="records", force_ascii=False))
        # one row per line keeps the daily git diff small
        body = ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows)
        (OUT / f"{name}.json").write_text('{"rows":[\n' + body + "\n]}\n", encoding="utf-8")
    with open(OUT / "meta.json", "w", encoding="utf-8") as fh:
        json.dump({"as_of": as_of, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}, fh)


def summary(res: dict) -> None:
    L = res["latest"].iloc[0]
    print(f"as of {L.as_of}: {L.n_below}/{L.n} below both ({L.pct_below:.1%}), "
          f"{L.n_above} above both ({L.pct_above:.1%}); a week earlier {L.pct_below_week_ago:.1%}")
    s = res["signals"]
    for side in SIDE.values():
        x = s[(s.side == side) & (s.date >= "2001-01-01")]
        done1, done4 = x[x.complete_1m], x[x.complete_4m]
        print(f"{side}: {len(x)} signals since 2001, last {x.date.iloc[-1] if len(x) else '-'}; "
              f"ACWI 1m up {(done1.ACWI_r1m >= 0).mean():.0%} (avg {done1.ACWI_r1m.mean():+.1%}), "
              f"4m up {(done4.ACWI_r4m >= 0).mean():.0%} (avg {done4.ACWI_r4m.mean():+.1%})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["update", "report"])
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "update":
        update_all(a.full)
    elif not all(cache_path(k).exists() for k in NASDAQ):
        update_nasdaq()
    res = run()
    export(res)
    summary(res)


if __name__ == "__main__":
    main()
