import gzip
import io
import json
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from viewer import server
from viewer.metadata import load_stars, save_stars, set_star, signature, summarize, sync_log_star, trailing_returns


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

    def test_dca_metadata_clears_trailing(self):
        data = {
            "name": "DCA Demo",
            "symbols": ["US:BRK.B"],
            "dca": {"enabled": True},
            "equity_curve": [
                {"time": "2014-01-02", "net": 1.0},
                {"time": "2024-01-02", "net": 2.5},
            ],
            "metrics": {
                "all": {
                    "start": "2014-01-02",
                    "end": "2024-01-02",
                    "net": {"total_return": 1.5, "cagr": 0.1, "max_drawdown": -0.2},
                    "benchmark": {"max_drawdown": -0.3},
                }
            },
        }
        item = summarize(data, [2, 1, 100])
        self.assertTrue(item["dca"])
        self.assertEqual(item["trailing"], {"5": None, "10": None})

    def test_server_gzip_and_etag(self):
        class _FakeSocket:
            def __init__(self, raw_request: bytes):
                self._rfile = io.BytesIO(raw_request)
                self._wfile = io.BytesIO()

            def makefile(self, mode, *args, **kwargs):
                return self._rfile if "r" in mode else self._wfile

            def sendall(self, data):
                self._wfile.write(data)

            def close(self):
                pass

        def dispatch(raw_request: bytes):
            sock = _FakeSocket(raw_request)
            server.ViewerHandler(sock, ("127.0.0.1", 0), None)
            raw_resp = sock._wfile.getvalue()
            head, _, body = raw_resp.partition(b"\r\n\r\n")
            lines = head.decode("iso-8859-1").split("\r\n")
            status = int(lines[0].split()[1])
            headers = {k.lower(): v for k, v in (line.split(": ", 1) for line in lines[1:] if ": " in line)}
            return status, headers, body

        with tempfile.TemporaryDirectory() as d, patch.object(server, "EXPERIMENTS_DIR", Path(d)), \
                patch.object(server, "_cache", None):
            server._report_gzip_cache.clear()
            folder = Path(d) / "demo"
            folder.mkdir()
            report = folder / "report.json"
            raw_bytes = json.dumps({"name": "Demo", "padding": "x" * 3000}).encode("utf-8")
            report.write_bytes(raw_bytes)

            status, headers, body = dispatch(
                b"GET /api/experiments/demo HTTP/1.1\r\nHost: localhost\r\nAccept-Encoding: gzip, deflate\r\n\r\n"
            )
            self.assertEqual(status, 200)
            self.assertEqual(headers.get("content-encoding"), "gzip")
            self.assertEqual(headers.get("cache-control"), "no-cache")
            self.assertIn("etag", headers)
            self.assertEqual(gzip.decompress(body), raw_bytes)

            etag = headers["etag"]
            status2, headers2, body2 = dispatch(
                f"GET /api/experiments/demo HTTP/1.1\r\nHost: localhost\r\nAccept-Encoding: gzip\r\nIf-None-Match: {etag}\r\n\r\n".encode("ascii")
            )
            self.assertEqual(status2, 304)
            self.assertEqual(headers2.get("etag"), etag)
            self.assertEqual(body2, b"")

            status3, headers3, body3 = dispatch(
                b"GET /api/experiments/demo HTTP/1.1\r\nHost: localhost\r\n\r\n"
            )
            self.assertEqual(status3, 200)
            self.assertNotIn("content-encoding", headers3)
            self.assertEqual(body3, raw_bytes)

    @unittest.skipUnless(shutil.which("node"), "Node is needed for browser math tests")
    def test_xirr_flows_accuracy_and_speed(self):
        app_js = (Path(__file__).resolve().parents[1] / "viewer" / "app.js").read_text(encoding="utf-8")
        start = app_js.index("function xirrFlows(flows)")
        end = app_js.index("function computeDcaWindow(", start)
        xirr_src = app_js[start:end]
        program = xirr_src + """
const assert = require('assert');
assert.strictEqual(xirrFlows([]), null);
assert.strictEqual(xirrFlows([{t: 0, cf: -100}, {t: 86400000, cf: -100}]), null);

const t0 = Date.UTC(2020, 0, 1);
const t1 = Date.UTC(2022, 0, 1);
const expected = Math.pow(1.21, 365.25 / ((t1 - t0) / 86400000)) - 1;
const rSimple = xirrFlows([{t: t0, cf: -1000}, {t: t1, cf: 1210}]);
assert(Math.abs(rSimple - expected) < 1e-10, `rSimple=${rSimple} expected=${expected}`);

const n = 7700;
const flows = [];
for (let i = 0; i < n; i++) {
  flows.push({t: t0 + i * 86400000 * 1.42, cf: -100});
}
flows.push({t: t0 + (n - 1) * 86400000 * 1.42, cf: 4967179.44});
const startMs = Date.now();
const rBig = xirrFlows(flows);
const elapsedMs = Date.now() - startMs;
assert(Number.isFinite(rBig) && rBig > 0.05 && rBig < 0.2, `rBig=${rBig}`);

const d0 = flows[0].t;
let npv = 0;
let scale = 0;
for (const f of flows) {
  const y = (f.t - d0) / 86400000 / 365.25;
  npv += f.cf / Math.pow(1 + rBig, y);
  scale += Math.abs(f.cf);
}
assert(Math.abs(npv) / scale < 1e-9, `relResidual=${Math.abs(npv) / scale}`);
console.log(JSON.stringify({rSimple, rBig, elapsedMs, relResidual: Math.abs(npv) / scale}));
"""
        t_start = time.perf_counter()
        out = subprocess.check_output(["node", "-e", program], text=True)
        elapsed = (time.perf_counter() - t_start) * 1000
        res = json.loads(out)
        self.assertLess(res["elapsedMs"], 200)
        self.assertLess(elapsed, 5000)

    def test_stars_persistence_and_index_integration(self):
        with tempfile.TemporaryDirectory() as d, patch.object(server, "EXPERIMENTS_DIR", Path(d)), \
                patch.object(server, "_cache", None):
            base = Path(d)
            folder = base / "demo"
            folder.mkdir()
            report = folder / "report.json"
            meta = folder / "meta.json"
            data = {
                "name": "Demo Strategy", "symbols": ["US:QQQ"],
                "metrics": {"all": {"start": "2020-01-01", "end": "2023-01-01",
                                    "net": {"max_drawdown": -0.2}, "benchmark": {"max_drawdown": -0.3}}},
            }
            report.write_text(json.dumps(data), encoding="utf-8")
            meta.write_text(json.dumps(summarize(data, signature(report))), encoding="utf-8")

            self.assertEqual(load_stars(base), set())
            res0 = server.list_experiments()
            self.assertFalse(res0["experiments"][0]["starred"])
            self.assertEqual(res0["facets"]["starred_count"], 0)
            orig_meta_bytes = meta.read_bytes()

            with patch.object(server, "summarize", side_effect=AssertionError):
                self.assertTrue(set_star(base, "demo", True, sync_log=False))
                res1 = server.list_experiments()
                self.assertTrue(res1["experiments"][0]["starred"])
                self.assertEqual(res1["facets"]["starred_count"], 1)

                self.assertFalse(set_star(base, "demo", False, sync_log=False))
                res2 = server.list_experiments()
                self.assertFalse(res2["experiments"][0]["starred"])
                self.assertEqual(res2["facets"]["starred_count"], 0)

            self.assertEqual(meta.read_bytes(), orig_meta_bytes)
            # Cache file should not embed starred state.
            cached = json.loads((base / ".index_cache.json").read_text(encoding="utf-8"))
            self.assertNotIn("starred", cached["demo"])

            # Tolerant parsing formats: list and {id: bool} mapping.
            (base / "stars.json").write_text(json.dumps(["a", "b", "a"]), encoding="utf-8")
            self.assertEqual(load_stars(base), {"a", "b"})
            (base / "stars.json").write_text(json.dumps({"a": True, "b": False, "c": 1}), encoding="utf-8")
            self.assertEqual(load_stars(base), {"a", "c"})
            self.assertEqual(save_stars(base, {"c", "a", "a"}), ["a", "c"])
            self.assertEqual(load_stars(base), {"a", "c"})

    def test_star_post_endpoint_and_log_sync(self):
        class _FakeSocket:
            def __init__(self, raw_request: bytes):
                self._rfile = io.BytesIO(raw_request)
                self._wfile = io.BytesIO()

            def makefile(self, mode, *args, **kwargs):
                return self._rfile if "r" in mode else self._wfile

            def sendall(self, data):
                self._wfile.write(data)

            def close(self):
                pass

        def dispatch(method: str, path: str, body: bytes = b""):
            headers = [f"{method} {path} HTTP/1.1", "Host: localhost"]
            if body:
                headers.append("Content-Type: application/json")
                headers.append(f"Content-Length: {len(body)}")
            raw = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body
            sock = _FakeSocket(raw)
            server.ViewerHandler(sock, ("127.0.0.1", 0), None)
            raw_resp = sock._wfile.getvalue()
            head, _, resp_body = raw_resp.partition(b"\r\n\r\n")
            lines = head.decode("iso-8859-1").split("\r\n")
            status = int(lines[0].split()[1])
            return status, json.loads(resp_body.decode("utf-8"))

        with tempfile.TemporaryDirectory() as d, patch.object(server, "EXPERIMENTS_DIR", Path(d)), \
                patch.object(server, "_cache", None):
            base = Path(d)
            folder = base / "demo_pipe"
            folder.mkdir()
            (folder / "report.json").write_text(json.dumps({"name": "TQQQ | R3"}), encoding="utf-8")
            log_path = base / "LOG.md"
            log_path.write_text(
                "# 实验总账 (Experiments Log)\n\n"
                "| ID | 日期 | 名称 | 标的 |\n"
                "| --- | --- | --- | --- |\n"
                "| `demo_pipe` | 2026-12-19 | TQQQ | R3 | US:QQQ, US:TQQQ |\n"
                "| `other` | 2026-12-19 | Other | US:SPY |\n",
                encoding="utf-8",
            )

            # Explicit set true
            status, payload = dispatch("POST", "/api/experiments/demo_pipe/star", json.dumps({"starred": True}).encode())
            self.assertEqual(status, 200)
            self.assertEqual(payload, {"id": "demo_pipe", "starred": True})
            self.assertIn("| `demo_pipe` | 2026-12-19 | ★ TQQQ | R3 | US:QQQ, US:TQQQ |", log_path.read_text(encoding="utf-8"))
            self.assertIn("| `other` | 2026-12-19 | Other | US:SPY |", log_path.read_text(encoding="utf-8"))

            # Idempotent re-star does not duplicate ★
            self.assertFalse(sync_log_star(log_path, "demo_pipe", True))

            # Empty body toggles true -> false
            status, payload = dispatch("POST", "/api/experiments/demo_pipe/star")
            self.assertEqual(status, 200)
            self.assertEqual(payload, {"id": "demo_pipe", "starred": False})
            self.assertIn("| `demo_pipe` | 2026-12-19 | TQQQ | R3 | US:QQQ, US:TQQQ |", log_path.read_text(encoding="utf-8"))

            # Empty body toggles false -> true
            status, payload = dispatch("POST", "/api/experiments/demo_pipe/star")
            self.assertEqual(status, 200)
            self.assertEqual(payload, {"id": "demo_pipe", "starred": True})

            # Explicit set false
            status, payload = dispatch("POST", "/api/experiments/demo_pipe/star", json.dumps({"starred": False}).encode())
            self.assertEqual(status, 200)
            self.assertEqual(payload, {"id": "demo_pipe", "starred": False})

            # Nonexistent experiment -> 404
            status, _ = dispatch("POST", "/api/experiments/missing_exp/star", b"{}")
            self.assertEqual(status, 404)

            # Invalid JSON / non-bool -> 400
            status, _ = dispatch("POST", "/api/experiments/demo_pipe/star", b"{bad")
            self.assertEqual(status, 400)
            status, _ = dispatch("POST", "/api/experiments/demo_pipe/star", json.dumps({"starred": "yes"}).encode())
            self.assertEqual(status, 400)
            status, _ = dispatch("POST", "/api/experiments/demo_pipe/star", json.dumps([True]).encode())
            self.assertEqual(status, 400)
