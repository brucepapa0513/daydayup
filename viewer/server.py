"""Zero-dependency local HTTP server for the TradingView backtest viewer."""

from __future__ import annotations

import argparse
import gzip
import threading
from collections import Counter, OrderedDict

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

if __package__:
    from .metadata import save_json, signature, summarize
else:
    from metadata import save_json, signature, summarize

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
VIEWER_DIR = WORKSPACE_ROOT / "viewer"
EXPERIMENTS_DIR = WORKSPACE_ROOT / "experiments"


ALIASES = {
    "CN_ETF:159915": "创业板ETF", "CN_ETF:510300": "沪深300ETF",
    "CN_ETF:510500": "中证500ETF", "CN_ETF:510880": "红利ETF",
    "CN_ETF:511010": "国债ETF", "CN_ETF:513100": "纳指ETF",
    "CN_ETF:513180": "恒生科技ETF", "CN_ETF:515080": "中证红利ETF",
    "CN_ETF:518880": "黄金ETF", "CN_IDX:000905": "中证500",
    "CN_IDX:399006": "创业板指", "HK:00700": "腾讯", "HK:01810": "小米",
    "US:AAPL": "苹果", "US:GOOGL": "谷歌",
}
_lock = threading.Lock()
_cache = None
_report_lock = threading.Lock()
_report_gzip_cache: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()
_REPORT_CACHE_MAX = 4
_COMPRESSIBLE_EXTS = {".html", ".js", ".css", ".json", ".svg"}


def _compress_gzip(raw: bytes) -> bytes:
    return gzip.compress(raw, compresslevel=4)


def _get_report_gzip(exp_id: str, report_path: Path, mtime_ns: int, size: int) -> bytes:
    key = (exp_id, mtime_ns, size)
    with _report_lock:
        cached = _report_gzip_cache.get(key)
        if cached is not None:
            _report_gzip_cache.move_to_end(key)
            return cached
    gz_bytes = _compress_gzip(report_path.read_bytes())
    with _report_lock:
        _report_gzip_cache[key] = gz_bytes
        _report_gzip_cache.move_to_end(key)
        while len(_report_gzip_cache) > _REPORT_CACHE_MAX:
            _report_gzip_cache.popitem(last=False)
    return gz_bytes


def market(symbol):
    return {"CN_ETF": "A股", "CN_IDX": "A股", "HK": "港股", "US": "美股"}.get(
        symbol.partition(":")[0], "美股" if ":" not in symbol else "其他")


def read_cache(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (ValueError, OSError):
        return {}


def valid_summary(item, stamp):
    return (isinstance(item, dict) and item.get("signature") == stamp
            and isinstance(item.get("symbols"), list)
            and {"name", "created_at"} <= item.keys()
            and isinstance(item.get("metrics"), dict)
            and isinstance(item["metrics"].get("all"), dict)
            and {"is", "oos"} <= item["metrics"].keys())


def list_experiments():
    global _cache
    path = EXPERIMENTS_DIR / ".index_cache.json"
    with _lock:
        if _cache is None:
            _cache = read_cache(path)
        current = {}
        for report in EXPERIMENTS_DIR.glob("*/report.json"):
            key = report.parent.name
            try:
                stamp = signature(report)
                item = _cache.get(key)
                if not valid_summary(item, stamp):
                    item = read_cache(report.with_name("meta.json"))
                    if not valid_summary(item, stamp):
                        item = summarize(json.loads(report.read_bytes()), stamp)
                current[key] = item
            except (OSError, ValueError, KeyError, AttributeError, TypeError):
                continue
        if current != _cache:
            _cache = current
            try:
                save_json(path, current)
            except OSError:
                pass

    items, symbols, markets = [], Counter(), Counter()
    for key, item in current.items():
        pool = item["symbols"]
        groups = sorted(set(map(market, pool)))
        symbols.update(set(pool))
        markets.update(groups)
        m = item["metrics"]["all"]
        oos = item["metrics"]["oos"]
        items.append(dict(item, id=key, name=item["name"] or key, markets=groups,
                          primary_symbol=next(iter(pool), None),
                          asset_mode="multi" if len(pool) > 1 else "single",
                          has_oos=bool(oos), cagr_net=m.get("cagr"),
                          total_return_net=m.get("total_return"), sharpe_net=m.get("sharpe"),
                          max_dd_net=m.get("max_drawdown"), bench_cagr=m.get("bench_cagr"),
                          bench_total_return=m.get("bench_total_return"),
                          bench_max_dd=m.get("bench_max_drawdown"),
                          oos_sharpe_net=(oos or {}).get("sharpe"), total_trades=m.get("total_trades")))
    items.sort(key=lambda x: (x["created_at"] or "", x["id"]), reverse=True)
    facets = {
        "symbols": [dict(symbol=s, count=n, market=market(s),
                         label=s.split(":")[-1] + " " + ALIASES[s] if s in ALIASES else s)
                    for s, n in sorted(symbols.items(), key=lambda pair: (-pair[1], pair[0]))],
        "markets": [dict(market=g, count=n) for g, n in markets.most_common()],
    }
    return {"experiments": items, "facets": facets}


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        # Keep daemon stdout clean unless debugging
        pass

    def _accepts_gzip(self) -> bool:
        return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

    def _send_not_modified(self, etag: str, cache_control: str = "no-cache") -> None:
        self.send_response(HTTPStatus.NOT_MODIFIED)
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", cache_control)
        self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_bytes(
        self,
        payload: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
        *,
        etag: str | None = None,
        cache_control: str = "no-store",
        compressible: bool = True,
        precompressed: bytes | None = None,
    ) -> None:
        if etag and self.headers.get("If-None-Match") == etag:
            self._send_not_modified(etag, cache_control)
            return

        use_gzip = compressible and self._accepts_gzip() and (
            precompressed is not None or len(payload) >= 1024
        )
        if use_gzip:
            body = precompressed if precompressed is not None else _compress_gzip(payload)
        else:
            body = payload

        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", cache_control)
        if etag:
            self.send_header("ETag", etag)
        if compressible or etag:
            self.send_header("Vary", "Accept-Encoding")
        if use_gzip:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(
            body,
            "application/json; charset=utf-8",
            status=status,
            cache_control="no-store",
            compressible=True,
        )

    def _send_file(self, file_path: Path) -> None:
        resolved = file_path.resolve()
        if not resolved.exists() or not resolved.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        if not str(resolved).startswith(str(VIEWER_DIR.resolve())):
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return

        stat = resolved.stat()
        etag = f'"{stat.st_mtime_ns}-{stat.st_size}"'
        if self.headers.get("If-None-Match") == etag:
            self._send_not_modified(etag, "no-cache")
            return

        mime_type, _ = mimetypes.guess_type(str(resolved))
        content = resolved.read_bytes()
        self._send_bytes(
            content,
            f"{mime_type or 'application/octet-stream'}; charset=utf-8",
            etag=etag,
            cache_control="no-cache",
            compressible=(resolved.suffix.lower() in _COMPRESSIBLE_EXTS),
        )

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)

        if req_path == "/" or req_path == "/index.html":
            self._send_file(VIEWER_DIR / "index.html")
            return

        if req_path in ("/app.js", "/explorer.js", "/explorer.css", "/rolling.js", "/rolling.css"):
            self._send_file(VIEWER_DIR / req_path[1:])
            return

        if req_path.startswith("/vendor/"):
            rel = req_path[len("/vendor/"):]
            if "/" in rel or ".." in rel:
                self.send_error(HTTPStatus.FORBIDDEN, "Invalid vendor path")
                return
            self._send_file(VIEWER_DIR / "vendor" / rel)
            return

        if req_path == "/api/experiments":
            self._send_json(list_experiments())
            return

        if req_path.startswith("/api/experiments/"):
            exp_id = req_path[len("/api/experiments/"):].strip("/")
            if not exp_id or "/" in exp_id or ".." in exp_id:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid experiment id")
                return
            report_path = (EXPERIMENTS_DIR / exp_id / "report.json").resolve()
            if not str(report_path).startswith(str(EXPERIMENTS_DIR.resolve())) or not report_path.exists():
                self._send_json({"error": f"Experiment '{exp_id}' not found"}, status=HTTPStatus.NOT_FOUND)
                return
            stat = report_path.stat()
            etag = f'"{stat.st_mtime_ns}-{stat.st_size}"'
            if self.headers.get("If-None-Match") == etag:
                self._send_not_modified(etag, "no-cache")
                return
            if self._accepts_gzip():
                gz_bytes = _get_report_gzip(exp_id, report_path, stat.st_mtime_ns, stat.st_size)
                self._send_bytes(
                    b"",
                    "application/json; charset=utf-8",
                    etag=etag,
                    cache_control="no-cache",
                    compressible=True,
                    precompressed=gz_bytes,
                )
            else:
                raw_bytes = report_path.read_bytes()
                self._send_bytes(
                    raw_bytes,
                    "application/json; charset=utf-8",
                    etag=etag,
                    cache_control="no-cache",
                    compressible=False,
                )
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def main() -> None:
    parser = argparse.ArgumentParser(description="Start TradingView backtest viewer server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ViewerHandler)
    print(f"DayDayUp TradingView Viewer running at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
