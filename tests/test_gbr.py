"""Offline tests on made-up data: python -m unittest discover tests"""
import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gbr  # noqa: E402
import live  # noqa: E402

NAMES = list(gbr.MARKETS)


def flat_panel(days: int = 260, end: str = "2026-12-18") -> pd.DataFrame:
    """Every market ends between its averages: 90 for long, 110 for 60 days, 105 on the last day."""
    idx = pd.bdate_range(end=end, periods=days)
    path = np.where(np.arange(days) < days - 60, 90.0, 110.0)
    path[-1] = 105
    return pd.DataFrame({n: path for n in NAMES}, index=idx)


class Universe(unittest.TestCase):
    def test_44_markets_and_39_needed(self):
        self.assertEqual((gbr.N, gbr.NEED), (44, 39))
        self.assertEqual(len({m[0] for m in gbr.MARKETS.values()}), 44)

    def test_every_market_has_a_live_stand_in(self):
        self.assertEqual(set(live.PROXY), set(gbr.MARKETS))
        self.assertEqual(live.currency("^FTSE"), "GBP")
        self.assertEqual(live.currency("NOVO-B.CO"), "DKK")
        self.assertEqual(live.currency("BAP"), "USD")


class FinalDay(unittest.TestCase):
    def test_half_published_day_does_not_count(self):
        px = flat_panel()
        px.iloc[-1, 20:] = np.nan
        self.assertEqual(gbr.last_final_day(px), (px.index[-2], []))

    def test_one_missing_market_is_enough_to_wait(self):
        px = flat_panel()
        px.iloc[-1, 7] = np.nan
        self.assertEqual(gbr.last_final_day(px), (px.index[-2], []))

    def test_silent_market_stops_blocking_and_is_named(self):
        px = flat_panel()
        px.iloc[-3:, 7] = np.nan
        self.assertEqual(gbr.last_final_day(px), (px.index[-4], []))
        px.iloc[-4:, 7] = np.nan
        self.assertEqual(gbr.last_final_day(px), (px.index[-1], [NAMES[7]]))

    def test_an_outage_of_many_markets_freezes_the_reading(self):
        px = flat_panel()
        px.iloc[-6:, :10] = np.nan
        self.assertEqual(gbr.last_final_day(px), (px.index[-7], []))

    def test_no_download_before_msci_publishes(self):
        fri = pd.Timestamp("2026-12-18")
        at = lambda s: dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc)  # noqa: E731
        self.assertFalse(gbr.msci_may_have_news(fri, at("2026-12-20 12:00")))
        self.assertFalse(gbr.msci_may_have_news(fri, at("2026-12-21 19:00")))
        self.assertTrue(gbr.msci_may_have_news(fri, at("2026-12-21 20:00")))


class Reading(unittest.TestCase):
    def with_last_day(self, below: int, above: int) -> pd.DataFrame:
        px = flat_panel()
        px.iloc[-1, :below] = 80
        px.iloc[-1, below:below + above] = 120
        return px

    def test_net_and_threshold(self):
        for below, above, fires in ((39, 0, True), (38, 0, False), (41, 2, True), (40, 2, False)):
            read = gbr.reading(gbr.states(self.with_last_day(below, above)))
            self.assertEqual((read.below.iloc[-1], read.above.iloc[-1]), (below, above))
            self.assertEqual(bool(gbr.crossings(-read.net).iloc[-1]), fires, (below, above))

    def test_flip_levels_predict_the_next_day(self):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range(end="2026-12-18", periods=300)
        px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .01, (300, 44)), axis=0)), index=idx, columns=NAMES)
        flip = gbr.flip_levels(px)
        for move in (-.08, -.02, 0, .015, .06):
            nxt = pd.concat([px, (px.iloc[-1] * (1 + move)).to_frame(idx[-1] + pd.offsets.BDay(1)).T])
            want = gbr.states(nxt).iloc[-1]
            got = (move > flip.hi).astype(int) - (move < flip.lo).astype(int)
            self.assertTrue((want == got).all(), move)


class Signals(unittest.TestCase):
    def fire(self, *spans: tuple[int, int], days: int = 80) -> list[int]:
        v = np.zeros(days)
        for a, b in spans:
            v[a:b] = 0.9
        idx = pd.bdate_range("2024-01-01", periods=days)
        return [idx.get_loc(d) for d in gbr.rule_signals(pd.Series(v, index=idx))]

    def test_repeat_needs_a_gap_and_a_clear_stretch(self):
        self.assertEqual(self.fire((10, 12)), [10])
        self.assertEqual(self.fire((10, 12), (14, 16)), [10])          # only 2 days clear
        self.assertEqual(self.fire((10, 11), (20, 21)), [10])          # clear, but 10 days after the last
        self.assertEqual(self.fire((10, 11), (30, 31)), [10, 30])
        self.assertEqual(self.fire((10, 30), (33, 34)), [10])          # long stay, short break


class Returns(unittest.TestCase):
    def test_a_month_is_20_weekdays(self):
        s = pd.Series(np.arange(100, 200, dtype=float))
        self.assertAlmostEqual(gbr.forward(s, 0, 20), 0.20)
        self.assertIsNone(gbr.forward(s, 90, 20))

    def test_holiday_is_filled_but_missing_close_is_not(self):
        days = pd.bdate_range("2026-12-14", periods=5)
        usa = pd.Series([100, 101, 101, 103, 104.0], index=days)       # 16th: US holiday
        ndq = pd.Series([10, 11, 13.0], index=days[[0, 1, 4]])         # 17th: Yahoo has a hole
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(gbr, "CACHE", Path(tmp)):
            gbr.store("ACWI", usa)
            for k in gbr.NASDAQ:
                gbr.store(k, ndq)
            got = gbr.benchmarks(days, usa).NDX.tolist()
        self.assertEqual(got[:3] + got[4:], [10, 11, 11, 13])
        self.assertTrue(np.isnan(got[3]))


class Live(unittest.TestCase):
    def setUp(self):
        self.days = pd.DatetimeIndex(["2026-12-22", "2026-12-23", "2026-12-24"])

    def test_moves_include_currency_and_ignore_glitches(self):
        close = pd.DataFrame({"^FTSE": [100, 102, 102.0], "SBK.JO": [200, 2, 2.0]}, index=self.days)
        fx = pd.DataFrame({"GBP": [1.30, 1.30, 1.313], "ZAR": [.05, .05, .05]}, index=self.days)
        mv = live.moves(close, fx, self.days)
        self.assertAlmostEqual(mv["United Kingdom"].iloc[1], 0.02)
        self.assertAlmostEqual(mv["United Kingdom"].iloc[2], 0.01)
        self.assertEqual(mv["South Africa"].iloc[1], 0)

    def test_official_levels_replace_estimates(self):
        px = flat_panel(end="2026-12-23")
        px.iloc[-1, 1:] = np.nan
        px.iloc[-1, 0] = 111
        final, _ = gbr.last_final_day(px)
        self.assertEqual(final, self.days[0])
        mv = pd.DataFrame(0.1, index=self.days, columns=NAMES)
        full = live.fill_in(px, final, mv)
        base = px.loc[final].iloc[1]
        self.assertAlmostEqual(full.loc[self.days[1]].iloc[0], 111)
        self.assertAlmostEqual(full.loc[self.days[2]].iloc[0], 111 * 1.1)
        self.assertAlmostEqual(full.loc[self.days[2]].iloc[1], base * 1.21)

    def test_currency_is_taken_at_1600_london(self):
        hours = pd.date_range("2026-07-01 12:00", periods=8, freq="h", tz="UTC")   # London is UTC+1
        rate = pd.Series(np.arange(8.0), index=hours)
        got = live.fix_rates({"GBPUSD=X": rate}, pd.DatetimeIndex(["2026-07-01"]))
        self.assertEqual(got.GBP.iloc[0], 2)      # the 14:00 UTC bar ends at 15:00 UTC, 16:00 London



class Nasdaq(unittest.TestCase):
    """FRED is slow and may refuse, so it is asked only for days Yahoo leaves out."""
    days = pd.bdate_range("2026-12-14", "2026-12-18")

    def fetch(self, yahoo_days, yahoo_fails=False):
        bars = pd.DataFrame({"Close": 100.0}, index=yahoo_days)
        csv = "observation_date,NASDAQCOM\n" + "".join(f"{d:%Y-%m-%d},200\n" for d in self.days)
        yf = mock.Mock()
        yf.download.side_effect = OSError("down") if yahoo_fails else None
        yf.download.return_value = bars
        with mock.patch.dict(sys.modules, {"yfinance": yf}), mock.patch("builtins.print"), \
                mock.patch.object(gbr.requests, "get", return_value=mock.Mock(text=csv)) as fred:
            return gbr.fetch_nasdaq("IXIC", "2026-12-14", self.days), fred.call_count

    def test_complete_yahoo_data_needs_no_fred(self):
        got, asked = self.fetch(self.days)
        self.assertEqual((asked, len(got)), (0, 5))

    def test_a_missing_day_comes_from_fred_and_the_rest_stays(self):
        got, asked = self.fetch(self.days.delete(2))
        self.assertEqual((asked, list(got)), (1, [100, 100, 200, 100, 100]))

    def test_fred_takes_over_when_yahoo_fails(self):
        got, asked = self.fetch(self.days, yahoo_fails=True)
        self.assertEqual((asked, list(got)), (1, [200] * 5))


if __name__ == "__main__":
    unittest.main()
