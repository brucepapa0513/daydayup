import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from viewer import server
from viewer.metadata import signature, summarize, trailing_returns


class ViewerIndexTests(unittest.TestCase):
    def test_incremental_index(self):
        with tempfile.TemporaryDirectory() as d, patch.object(server, "EXPERIMENTS_DIR", Path(d)), \
                patch.object(server, "_cache", None):
            folder = Path(d) / "demo"
            folder.mkdir()
            report = folder / "report.json"
            meta = folder / "meta.json"
            data = {
                "name": "Original", "symbols": ["HK:00700", "US:QQQ"],
                "metrics": {"all": {"start": "2020-01-01", "end": "2023-01-01",
                                    "net": {"max_drawdown": -0.2}, "benchmark": {"max_drawdown": -0.5}}},
            }
            report.write_text(json.dumps(data))
            meta.write_text(json.dumps(summarize(data, signature(report))))
            with patch.object(server, "summarize", side_effect=AssertionError):
                result = server.list_experiments()
                self.assertEqual(len(result["facets"]["markets"]), 2)
                item = result["experiments"][0]
                self.assertFalse(item["has_oos"])
                self.assertAlmostEqual(item["metrics"]["all"]["dd_improvement"], 0.3)
                meta.unlink()
                server._cache = None
                self.assertEqual(server.list_experiments(), result)
            meta.write_text(json.dumps(item))
            data["name"] = "Updated report"
            report.write_text(json.dumps(data))
            self.assertEqual(server.list_experiments()["experiments"][0]["name"], data["name"])
            report.unlink()
            self.assertEqual(server.list_experiments()["experiments"], [])

    def test_trailing_net_returns(self):
        curve = [{"time": t, "net": nav} for t, nav in [
            ("2014-02-28", 1), ("2019-02-28", 2), ("2019-03-01", 3), ("2024-02-29", 4)]]
        five = trailing_returns(curve, 5)
        self.assertEqual(five["start"], "2019-02-28")
        self.assertEqual(five["total_return"], 1)
        self.assertAlmostEqual(five["cagr"], 2 ** (365.25 / 1827) - 1)
        self.assertEqual(trailing_returns(curve, 10)["total_return"], 3)
        self.assertIsNone(trailing_returns(curve[1:], 10))
        self.assertIsNone(trailing_returns(curve[2:], 5))
        curve[2]["net"] = None
        self.assertIsNone(trailing_returns(curve, 5))
