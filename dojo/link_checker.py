"""
Automated live URL reachability & open-access health checker for Machine Learning Dojo.

Verifies that every official URL in `registry/provenance.json` and `datasets/MANIFEST.json`
resolves cleanly without dead links (404/DNS errors).
"""
from __future__ import annotations

import concurrent.futures
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _probe_url(label: str, url: str, timeout: float = 18.0) -> Tuple[str, str, int, str]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    for attempt in range(2):
        for method in ("HEAD", "GET"):
            req = urllib.request.Request(url, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return label, url, int(resp.status), "ok"
            except urllib.error.HTTPError as e:
                if method == "HEAD" and e.code in (403, 405):
                    continue
                if e.code in (403, 429):
                    return label, url, int(e.code), "live_waf_protected"
                return label, url, int(e.code), f"http_error_{e.code}"
            except Exception as exc:
                if method == "HEAD" or attempt == 0:
                    continue
                return label, url, 0, str(exc)
    return label, url, 0, "unreachable"


def check_all_links(root: Path = PROJECT_ROOT, max_workers: int = 10) -> Dict[str, object]:
    prov = json.loads((root / "registry" / "provenance.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "datasets" / "MANIFEST.json").read_text(encoding="utf-8"))

    targets: List[Tuple[str, str]] = []
    for s in prov["sources"]:
        targets.append((f"source:{s['id']}", s["url"]))
        if s.get("pdf_url"):
            targets.append((f"pdf:{s['id']}", s["pdf_url"]))
        if s.get("repo_url"):
            targets.append((f"repo:{s['id']}", s["repo_url"]))
    for ds in manifest["datasets"]:
        for f in ds["files"]:
            targets.append((f"dataset:{ds['id']}/{f['filename']}", f["url"]))

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_probe_url, label, url) for label, url in targets]
        for fut in concurrent.futures.as_completed(futs):
            label, url, status, note = fut.result()
            results.append({"label": label, "url": url, "status": status, "note": note})

    results.sort(key=lambda r: r["label"])
    broken = [r for r in results if r["note"] not in ("ok", "live_waf_protected")]
    return {
        "total": len(results),
        "ok": len(broken) == 0,
        "live_count": len(results) - len(broken),
        "broken": broken,
        "results": results,
    }
