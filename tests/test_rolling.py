"""Compare the viewer's JavaScript to a separate calendar and statistics implementation."""
import json
import shutil
import statistics
import subprocess
import unittest
from bisect import bisect_right
from datetime import date, timedelta
from pathlib import Path


@unittest.skipUnless(shutil.which("node"), "Node is needed for browser math tests")
class RollingTests(unittest.TestCase):
    def calculate(self, curve, years=5, scope="all", end=None, **dates):
        js = Path(__file__).resolve().parents[1] / "viewer" / "rolling.js"
        program = js.read_text() + """
const {curve, prefs, end} = JSON.parse(require('fs').readFileSync(0,'utf8'));
const windows = rollingWindows(curve, prefs.years);
const {rows} = rollingRange(curve, windows, end, prefs);
console.log(JSON.stringify([rows, ...["net","benchmark","excess"].map(k=>rollingStats(rows,k))]));
"""
        payload = dict(curve=curve, end=len(curve)-1 if end is None else end,
                       prefs=dict(years=years, range=scope, **dates))
        return json.loads(subprocess.check_output(["node", "-e", program], input=json.dumps(payload), text=True))

    def test_calendar_and_statistics(self):
        dates = [date(2018, 1, 1) + timedelta(days=i) for i in range(2500)]
        dates = [d for d in dates if d.weekday() < 5]
        curve = [dict(time=str(d), net=100+i%79, benchmark=200+i%53) for i,d in enumerate(dates)]
        rows, *stats = self.calculate(curve)
        expected = []
        for end, day in enumerate(dates):
            try:
                cutoff = day.replace(year=day.year-5)
            except ValueError:
                cutoff = date(day.year-5, 2, 28)
            start = bisect_right(dates, cutoff) - 1
            if start < 0:
                continue
            years = (day-dates[start]).days/365.25
            a, b = [(curve[end][k]/curve[start][k])**(1/years)-1 for k in ("net","benchmark")]
            self.assertEqual((rows[len(expected)]["start"], rows[len(expected)]["end"]), (start, end))
            expected.append((a,b,a-b))
        for key, result, values in zip(("net","benchmark","excess"), stats, zip(*expected)):
            self.assertEqual(result["n"], len(values))
            self.assertAlmostEqual(result["min"][key], min(values))
            self.assertAlmostEqual(result["max"][key], max(values))
            self.assertAlmostEqual(result["mean"], statistics.mean(values))
            self.assertAlmostEqual(result["quantiles"][2], statistics.median(values))
            self.assertAlmostEqual(result["current"][key], values[-1])
            rank = sum(1 if v < values[-1] else .5 if v == values[-1] else 0 for v in values)
            self.assertAlmostEqual(result["percentile"], 100*rank/len(values))

    def test_short_missing_and_ties(self):
        curve = [dict(time=d, net=1) for d in ("2019-02-28","2024-02-28","2024-02-29")]
        self.assertIsNone(self.calculate(curve[:1])[1])
        self.assertIsNone(self.calculate(curve[:2])[1]["percentile"])
        _, net, bench, excess = self.calculate(curve)
        self.assertEqual(net["percentile"], 50)
        self.assertIsNone(bench)
        self.assertIsNone(excess)
        curve[1]["net"] = 0
        self.assertIsNone(self.calculate(curve)[1])

    def test_complete_window_and_observation_cutoff(self):
        curve = [dict(time=f"{y}-01-02", net=y-2000, benchmark=1) for y in range(2005, 2027)]
        for years in (3, 5):
            rows, net, _, _ = self.calculate(curve, years, "10", end=19)
            self.assertEqual(rows[0]["from"], "2014-01-02")
            self.assertEqual(rows[-1]["time"], "2024-01-02")
            self.assertEqual(net["n"], 11-years)
            days = (date(2024, 1, 2)-date(2024-years, 1, 2)).days
            self.assertAlmostEqual(net["current"]["net"], (24/(24-years))**(365.25/days)-1)
            curve[-1]["net"] *= 10
            self.assertEqual(net, self.calculate(curve, years, "10", end=19)[1])
        rows = self.calculate(curve, 3, "custom", end=19, start="2017-01-03", finish="2026-01-02")[0]
        self.assertEqual(rows[0]["from"], "2018-01-02")
        self.assertEqual(rows[-1]["time"], "2024-01-02")
        self.assertFalse(self.calculate(curve, 3, "custom", start="1999-01-01", finish="2001-02-01")[0])

    def test_non_trading_boundary(self):
        curve = [dict(time=d, net=1) for d in ("2015-01-01","2019-01-04","2019-01-07","2024-01-05")]
        self.assertEqual(self.calculate(curve)[0][-1]["from"], "2019-01-04")
        self.assertFalse(self.calculate(curve, 5, "5")[0])
