"""Shared, standard-library-only experiment index format."""
import json
import re
import tempfile
from math import isfinite
from datetime import date
from pathlib import Path

VERSION = 2
STARS_FILENAME = "stars.json"


def signature(path):
    stat = path.stat()
    return [VERSION, stat.st_mtime_ns, stat.st_size]


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", delete=False)
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, allow_nan=False)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def load_stars(experiments_dir: Path) -> set[str]:
    path = Path(experiments_dir) / STARS_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    if isinstance(data, dict):
        if "starred" in data and isinstance(data["starred"], list):
            return {str(s) for s in data["starred"] if isinstance(s, str) and s}
        return {str(k) for k, v in data.items() if isinstance(k, str) and k and v}
    if isinstance(data, list):
        return {str(s) for s in data if isinstance(s, str) and s}
    return set()


def save_stars(experiments_dir: Path, stars: set[str] | list[str]) -> list[str]:
    ordered = sorted({str(s) for s in stars if isinstance(s, str) and s})
    save_json(Path(experiments_dir) / STARS_FILENAME, {"starred": ordered})
    return ordered


def sync_log_star(log_path: Path, exp_id: str, starred: bool) -> bool:
    log_path = Path(log_path)
    if not log_path.exists():
        return False
    text = log_path.read_text(encoding="utf-8")
    pattern = re.compile(rf"^(\|\s*`{re.escape(exp_id)}`\s*\|\s*[^|]*\|\s*)(?:★\s*)?")
    replacement = r"\1★ " if starred else r"\1"
    changed = False
    new_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        new_line, count = pattern.subn(replacement, line, count=1)
        if count and new_line != line:
            changed = True
        new_lines.append(new_line)
    if changed:
        log_path.write_text("".join(new_lines), encoding="utf-8")
    return changed


def set_star(experiments_dir: Path, exp_id: str, starred: bool, sync_log: bool = True) -> bool:
    stars = load_stars(experiments_dir)
    flag = bool(starred)
    if flag:
        stars.add(exp_id)
    else:
        stars.discard(exp_id)
    save_stars(experiments_dir, stars)
    if sync_log:
        sync_log_star(Path(experiments_dir) / "LOG.md", exp_id, flag)
    return flag


def trailing_returns(curve, years):
    """Match the detail chart's calendar anniversary and actual-day CAGR."""
    if not curve:
        return None
    end = date.fromisoformat(curve[-1]["time"])
    try:
        cutoff = end.replace(year=end.year - years)
    except ValueError:  # February 29 in a non-leap target year
        cutoff = end.replace(year=end.year - years, day=28)
    boundary = cutoff.isoformat()
    for point in reversed(curve):
        nav = point.get("net")
        if not isinstance(nav, (float, int)) or not isfinite(nav) or nav <= 0:
            return None
        if point["time"] <= boundary:
            days = (end - date.fromisoformat(point["time"])).days
            ratio = curve[-1]["net"] / nav
            if not isfinite(ratio):
                return None
            return {"start": point["time"], "end": curve[-1]["time"],
                    "total_return": ratio - 1, "cagr": ratio ** (365.25 / days) - 1}
    return None


def summarize(report, stamp):
    fields = ("name", "created_at", "hypothesis", "symbols", "benchmark_name", "oos_start")
    item = {key: report.get(key) for key in fields}
    item["signature"] = stamp
    item["symbols"] = item["symbols"] or []
    item["max_gross_leverage"] = report.get("config", {}).get("max_gross_leverage")
    dca = bool((report.get("dca") or {}).get("enabled"))
    item["dca"] = dca
    metrics = item["metrics"] = {}
    for key in ("all", "is", "oos"):
        scope = report["metrics"].get(key)
        if not scope:
            metrics[key] = None
            continue
        bench = scope.get("benchmark") or {}
        values = metrics[key] = dict(scope["net"])
        values.update(scope.get("trades") or {})
        values["excess_cagr"] = scope.get("excess_cagr")
        for field in ("cagr", "max_drawdown", "total_return"):
            values["bench_" + field] = bench.get(field)
        dd, base = values.get("max_drawdown"), bench.get("max_drawdown")
        values["dd_improvement"] = dd - base if None not in (dd, base) else None
    full = report["metrics"]["all"]
    item["start"], item["end"] = full["start"], full["end"]
    days = (date.fromisoformat(full["end"]) - date.fromisoformat(full["start"])).days
    item["years"] = round(days / 365.2425, 3)
    if dca:
        # The DCA equity curve is "market value / cumulative contributions",
        # not a unit NAV.  A ratio of two points is not a trailing return, so
        # leave these summary columns empty rather than show a wrong number.
        item["trailing"] = {str(y): None for y in (5, 10)}
    else:
        item["trailing"] = {str(y): trailing_returns(report.get("equity_curve"), y) for y in (5, 10)}
    return item
