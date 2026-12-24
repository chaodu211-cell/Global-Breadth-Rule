#!/usr/bin/env python3
"""
Estimate today's Global Breadth reading before MSCI publishes it.

MSCI releases levels only after the close, so during the day each market is moved from its last
official level by a stand-in: the national index, or a small basket of its largest shares,
converted to USD. MSCI values currencies at 16:00 London, so the estimate does too once that
hour has passed. Markets MSCI has already published for the day use the official level.

  python live.py             # write data/live.json from current quotes
  python live.py backtest    # measure the estimate against official closes, data/accuracy.json

The basket weights were fitted on 2025 only (non-negative least squares on daily USD returns),
so the 2026 days in the backtest are a fair test of them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

import gbr

LONDON = "Europe/London"
PROXY: dict[str, dict[str, float]] = {
    "USA": {"^GSPC": 1}, "Canada": {"^GSPTSE": 1}, "Brazil": {"^BVSP": 1}, "Mexico": {"^MXX": 1},
    "Chile": {"SQM-B.SN": .12, "CHILE.SN": .11, "CENCOSUD.SN": .07, "COPEC.SN": .08, "FALABELLA.SN": .09,
              "BSANTANDER.SN": .14, "ENELAM.SN": .05, "LTM.SN": .08, "BCI.SN": .06, "ECH": .18},
    "Colombia": {"CIB": .26, "ISA.CL": .16, "CIBEST.CL": .14, "COLO": .08, "ICOLCAP.CL": .37},
    "Peru": {"BAP": .56, "SCCO": .33, "BVN": .11},
    "Austria": {"EBS.VI": .66, "OMV.VI": .20, "VER.VI": .14}, "Belgium": {"^BFX": 1},
    "Czech Republic": {"CEZ.PR": .61, "KOMB.PR": .26, "MONET.PR": .13},
    "Denmark": {"^OMXC25": .49, "NOVO-B.CO": .45, "DSV.CO": .04}, "Finland": {"^OMXH25": 1},
    "France": {"^FCHI": 1}, "Germany": {"^GDAXI": 1},
    "Greece": {"GD.AT": .63, "ETE.AT": .17, "EUROB.AT": .13, "TPEIR.AT": .12},
    "Hungary": {"OTP.BD": .69, "MOL.BD": .14, "RICHTER.BD": .17},
    "Ireland": {"^ISEQ": .47, "A5G.IR": .14, "KRZ.IR": .12, "KRX.IR": .12, "BIRG.IR": .14},
    "Italy": {"FTSEMIB.MI": 1},
    "Netherlands": {"^AEX": .46, "ASML.AS": .31, "PRX.AS": .05, "INGA.AS": .07, "ADYEN.AS": .05, "ASM.AS": .03},
    "Norway": {"OBX.OL": 1},
    "Poland": {"PKO.WA": .22, "PKN.WA": .16, "PZU.WA": .15, "PEO.WA": .14, "KGH.WA": .07, "LPP.WA": .07,
               "ALE.WA": .09, "DNP.WA": .09},
    "Portugal": {"PSI20.LS": .22, "EDP.LS": .45, "GALP.LS": .21, "JMT.LS": .16},
    "Spain": {"^IBEX": 1}, "Sweden": {"^OMX": 1}, "Switzerland": {"^SSMI": 1}, "Turkey": {"XU100.IS": 1},
    "United Kingdom": {"^FTSE": 1}, "Australia": {"^AXJO": 1}, "China": {"^HSCE": 1},
    "Hong Kong": {"^HSI": .10, "1299.HK": .29, "0388.HK": .17, "0016.HK": .14, "0669.HK": .07, "0002.HK": .16,
                  "SEA": .04},
    "India": {"^NSEI": 1},
    "Indonesia": {"^JKSE": .53, "BBCA.JK": .21, "BBRI.JK": .14, "BMRI.JK": .07, "TLKM.JK": .06, "ASII.JK": .04},
    "Japan": {"^N225": .26, "1306.T": .62, "8306.T": .08, "7203.T": .04},
    "Korea": {"^KS11": .78, "005930.KS": .19, "000660.KS": .05}, "Malaysia": {"^KLSE": 1},
    "New Zealand": {"^NZ50": .25, "FPH.NZ": .32, "AIA.NZ": .22, "IFT.NZ": .16},
    "Philippines": {"EPHE": .78},
    "Singapore": {"^STI": .40, "D05.SI": .16, "GRAB": .12, "O39.SI": .06, "U11.SI": .13},
    "Taiwan": {"^TWII": 1.04},
    "Thailand": {"DELTA.BK": .12, "PTT.BK": .21, "ADVANC.BK": .18, "CPALL.BK": .19, "AOT.BK": .09, "KBANK.BK": .13},
    "Egypt": {"COMI.CA": .55, "TMGH.CA": .16, "EAST.CA": .10},
    "Israel": {"LUMI.TA": .18, "POLI.TA": .12, "TEVA": .10, "CHKP": .10, "NICE": .06, "EIS": .35},
    "Morocco": {},          # no quote available: only the currency moves it
    "South Africa": {"^J200.JO": .92, "GFI.JO": .04, "ANG.JO": .04, "FSR.JO": .03, "SBK.JO": .03},
}
CURRENCY = {  # by symbol, then by exchange suffix; anything else is quoted in USD
    "^GSPTSE": "CAD", "^BVSP": "BRL", "^MXX": "MXN", "^BFX": "EUR", "^OMXC25": "DKK", "^OMXH25": "EUR",
    "^FCHI": "EUR", "^GDAXI": "EUR", "^ISEQ": "EUR", "^AEX": "EUR", "^IBEX": "EUR", "^OMX": "SEK",
    "^SSMI": "CHF", "^FTSE": "GBP", "^AXJO": "AUD", "^HSCE": "HKD", "^HSI": "HKD", "^NSEI": "INR",
    "^JKSE": "IDR", "^N225": "JPY", "^KS11": "KRW", "^KLSE": "MYR", "^NZ50": "NZD", "^STI": "SGD",
    "^TWII": "TWD",
    ".SN": "CLP", ".CL": "COP", ".VI": "EUR", ".PR": "CZK", ".CO": "DKK", ".AT": "EUR", ".BD": "HUF",
    ".IR": "EUR", ".MI": "EUR", ".AS": "EUR", ".OL": "NOK", ".WA": "PLN", ".LS": "EUR", ".IS": "TRY",
    ".HK": "HKD", ".JK": "IDR", ".T": "JPY", ".KS": "KRW", ".NZ": "NZD", ".SI": "SGD", ".BK": "THB",
    ".CA": "EGP", ".TA": "ILS", ".JO": "ZAR",
}
GLITCH = 0.40               # a one-day move this large is a bad quote (Yahoo mixes units at times)
NEAR = 2                    # within this many markets of the trigger the estimate cannot decide


def currency(symbol: str) -> str:
    dot = symbol.rfind(".")
    return CURRENCY.get(symbol) or CURRENCY.get(symbol[dot:] if dot > 0 else "", "USD")


SYMBOLS = sorted({s for basket in PROXY.values() for s in basket})
FX = sorted({currency(s) for s in SYMBOLS} - {"USD"} | {"MAD"})


# --------------------------------------------------------------------------------- quotes
def yahoo(symbols: list[str], span: str, interval: str) -> tuple[dict[str, pd.Series], dict[str, dict]]:
    """Closes by UTC time, and Yahoo's session details where it gives them.

    The batch endpoint answers for 20 symbols at a time; yfinance fills in what it leaves out.
    """
    closes: dict[str, pd.Series] = {}
    meta: dict[str, dict] = {}
    for i in range(0, len(symbols), 20):
        for host in ("query1", "query2"):
            try:
                r = gbr.SESSION.get(f"https://{host}.finance.yahoo.com/v7/finance/spark", timeout=20,
                                    params={"symbols": ",".join(symbols[i:i + 20]), "range": span, "interval": interval})
                r.raise_for_status()
                for x in r.json()["spark"]["result"]:
                    got = x["response"][0]
                    s = pd.Series(got["indicators"]["quote"][0].get("close"), dtype="float64",
                                  index=pd.to_datetime(got.get("timestamp", []), unit="s", utc=True)).dropna()
                    if len(s):
                        closes[x["symbol"]], meta[x["symbol"]] = s, got["meta"]
                break
            except Exception as e:  # noqa: BLE001
                print(f"Yahoo {host}: {e}")
    missing = [s for s in symbols if s not in closes]
    if missing:
        import yfinance as yf
        logging.getLogger("yfinance").setLevel(logging.CRITICAL)
        df = yf.download(missing, period=span, interval=interval, progress=False, auto_adjust=False)["Close"]
        df = df.to_frame(missing[0]) if isinstance(df, pd.Series) else df
        for s in df:
            c = df[s].dropna()
            if len(c):
                closes[s] = c.tz_localize("UTC") if c.index.tz is None else c.tz_convert("UTC")
    return closes, meta


def by_day(closes: dict[str, pd.Series], meta: dict[str, dict]) -> pd.DataFrame:
    """Daily closes on each exchange's own calendar date (Sydney's Thursday starts on Wednesday UTC)."""
    cols = {}
    for s, c in closes.items():
        local = c.index + pd.Timedelta(seconds=meta.get(s, {}).get("gmtoffset", 0))
        c = pd.Series(c.to_numpy(), index=local.tz_localize(None).normalize())
        cols[s] = c[~c.index.duplicated(keep="last")]
    return pd.DataFrame(cols).sort_index()


def fix_rates(hourly: dict[str, pd.Series], days: pd.DatetimeIndex) -> pd.DataFrame:
    """USD value of each currency at 16:00 London, or the latest rate if that is still to come."""
    ends = pd.DatetimeIndex([(d + pd.Timedelta(hours=16)).tz_localize(LONDON) for d in days]).tz_convert("UTC")
    out = {}
    for cur in FX:
        s = hourly.get(f"{cur}USD=X")
        if s is not None and len(s):
            at = s.index.searchsorted(ends) - 1       # last bar that starts before 16:00
            out[cur] = np.where(at >= 0, s.to_numpy()[np.maximum(at, 0)], np.nan)
    return pd.DataFrame(out, index=days)


# ------------------------------------------------------------------------------- estimate
def moves(close: pd.DataFrame, fx: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Estimated daily USD return of every market on `days`; the first day only sets the base."""
    grid = close.reindex(close.index.union(days)).ffill().reindex(days)
    local = grid.pct_change(fill_method=None)
    local = local.where(local.abs() < GLITCH, 0).fillna(0)
    rate = fx.reindex(days).ffill().pct_change(fill_method=None).fillna(0)
    out = {}
    for market, basket in PROXY.items():
        if not basket:
            out[market] = rate["MAD"] if "MAD" in rate else pd.Series(0.0, index=days)
            continue
        total = pd.Series(0.0, index=days)
        for s, w in basket.items():
            r = local[s] if s in local else pd.Series(0.0, index=days)
            cur = currency(s)
            if cur != "USD" and cur in rate:
                r = (1 + r) * (1 + rate[cur]) - 1
            total += w * r
        out[market] = total
    return pd.DataFrame(out)[list(gbr.MARKETS)]


def fill_in(px: pd.DataFrame, final: pd.Timestamp, mv: pd.DataFrame) -> pd.DataFrame:
    """Extend the official panel past `final`, keeping official levels where they exist."""
    out = px.loc[:final].ffill()
    for day in mv.index[mv.index > final]:
        guess = out.iloc[-1] * (1 + mv.loc[day])
        known = px.loc[day] if day in px.index else pd.Series(np.nan, index=px.columns)
        out.loc[day] = known.where(known.notna(), guess)
    return out


def phase(market: str, day: pd.Timestamp, close: pd.DataFrame, meta: dict[str, dict], now: dt.datetime) -> str:
    """closed / open / waiting: has this market's session for `day` ended, started, or neither?"""
    for s in PROXY[market]:
        if s in close and pd.notna(close[s].get(day, np.nan)):
            end = meta.get(s, {}).get("currentTradingPeriod", {}).get("regular", {}).get("end")
            return "open" if end and now.timestamp() < end else "closed"
    return "waiting"


def estimate(now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    px = gbr.panel()
    final, _ = gbr.last_final_day(px)
    out = {"at": now.strftime("%Y-%m-%dT%H:%MZ"), "final": f"{final:%Y-%m-%d}"}
    closes, meta = yahoo(SYMBOLS, "1mo", "1d")
    close = by_day(closes, meta)
    traded = close.index[(close.index.weekday < 5) & (close.index > final)]
    if not len(traded):
        return {"status": "idle", **out}
    if len(closes) < 0.8 * len(SYMBOLS):
        raise RuntimeError(f"only {len(closes)} of {len(SYMBOLS)} quotes arrived")
    day = traded[-1]
    days = pd.bdate_range(final, day)
    hourly, _ = yahoo([f"{c}USD=X" for c in FX], "1mo", "1h")
    mv = moves(close, fix_rates(hourly, days), days)
    full = fill_in(px, final, mv)
    path = gbr.states(full.iloc[-gbr.SLOW - len(days):]).loc[days[1]:]
    st = path.iloc[-1]
    published = px.reindex(path.index).notna()
    known = published.loc[day]
    chg = full.loc[day] / full.loc[final] - 1
    below, above = int((st == -1).sum()), int((st == 1).sum())
    ph = {m: "closed" if known[m] else phase(m, day, close, meta, now) for m in gbr.MARKETS}
    acc = gbr.DATA / "accuracy.json"
    return {"status": "ok", **out, "day": f"{day:%Y-%m-%d}", "below": below, "above": above,
            "net": gbr.rnd((above - below) / gbr.N), "official": int(known.sum()),
            "phase": {k: sum(v == k for v in ph.values()) for k in ("closed", "open", "waiting")},
            "near": abs(above - below) >= gbr.NEED - NEAR, "missing": sorted(set(SYMBOLS) - set(closes)),
            "accuracy": json.loads(acc.read_text()) if acc.exists() else None,
            # earlier days MSCI has not finished publishing, most often yesterday
            "pending": [{"day": f"{d:%Y-%m-%d}", "below": int((r == -1).sum()), "above": int((r == 1).sum()),
                         "official": int(published.loc[d].sum())} for d, r in path.iloc[:-1].iterrows()],
            "markets": [{"en": m, "chg": gbr.rnd(chg[m], 5), "state": int(st[m]), "phase": ph[m],
                         "official": bool(known[m])} for m in gbr.MARKETS]}


# ------------------------------------------------------------------------------- backtest
def score(guess: pd.Series, truth: pd.Series) -> dict:
    e = (guess - truth).abs()
    return {"days": len(e), "exact": gbr.rnd((e == 0).mean(), 3), "within1": gbr.rnd((e <= 1).mean(), 3),
            "within2": gbr.rnd((e <= 2).mean(), 3), "mean": gbr.rnd(e.mean(), 2), "max": int(e.max())}


def backtest(start: str = "2026-01-01") -> dict:
    """One-day-ahead estimates from closing quotes against the official reading of the same day."""
    px = gbr.panel()
    final, _ = gbr.last_final_day(px)
    days = pd.bdate_range(pd.Timestamp(start) - pd.offsets.BDay(3), final)
    closes, meta = yahoo(SYMBOLS, "2y", "1d")
    hourly, _ = yahoo([f"{c}USD=X" for c in FX], "2y", "1h")
    mv = moves(by_day(closes, meta), fix_rates(hourly, days), days)
    px = px.loc[:final]
    guess = px.shift(1).loc[days] * (1 + mv)
    fast = (px.rolling(gbr.FAST - 1).sum().shift(1).loc[days] + guess) / gbr.FAST
    slow = (px.rolling(gbr.SLOW - 1).sum().shift(1).loc[days] + guess) / gbr.SLOW
    est = ((guess > fast) & (guess > slow)).sum(axis=1) - ((guess < fast) & (guess < slow)).sum(axis=1)
    truth = gbr.reading(gbr.states(px))
    truth = (truth.above - truth.below)
    keep = days[days >= start]
    return {"from": f"{keep[0]:%Y-%m-%d}", "to": f"{keep[-1]:%Y-%m-%d}", **score(est[keep], truth[keep]),
            "yesterday": score(truth.shift(1)[keep], truth[keep])}


def main() -> None:
    ap = argparse.ArgumentParser(description="Intraday estimate of the Global Breadth reading")
    ap.add_argument("cmd", nargs="?", choices=["now", "backtest"], default="now")
    a = ap.parse_args()
    gbr.DATA.mkdir(exist_ok=True)
    if a.cmd == "backtest":
        res = backtest()
        (gbr.DATA / "accuracy.json").write_text(json.dumps(res) + "\n")
        print(res)
        return
    try:
        res = estimate()
    except Exception as e:  # noqa: BLE001  the page then shows the official reading alone
        print(f"WARNING no estimate: {e}")
        res = {"status": "failed", "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}
    (gbr.DATA / "live.json").write_text(gbr.dump(res), encoding="utf-8")
    print({k: v for k, v in res.items() if k != "markets"})


if __name__ == "__main__":
    main()
