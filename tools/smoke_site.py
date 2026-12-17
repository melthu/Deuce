"""
Open the site in a real browser and check that it paints.

    python tools/smoke_site.py site/            # a built site, served locally
    python tools/smoke_site.py https://melthu.github.io/deuce/

Every other check reads the JSON. This one catches what only a browser sees:
a JavaScript error that leaves the page blank, an index.html that points at a
script that is not there, a payload the frontend can no longer read.

It deliberately knows nothing about the page's layout, only the data contract:
the page must load `data/tournaments.json` and show the newest finished
tournament's name somewhere on the home page, without an uncaught error. That
holds for the current frontend and for any redesign that keeps the contract.

Exits non-zero with the reason. Needs `pip install playwright` and a Chromium
(`playwright install chromium`); set CHROMIUM_PATH to use another binary.
"""
import functools
import http.server
import json
import os
import sys
import threading
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import sync_playwright

TIMEOUT_MS = 30_000
MIN_TEXT = 200          # characters of visible text; a blank shell has ~0


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(directory: str) -> str:
    handler = functools.partial(_Quiet, directory=directory)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}/"


def newest_finished(index: list[dict]) -> dict:
    done = [e for e in index if e.get("status") != "upcoming"]
    return max(done or index, key=lambda e: e.get("date", ""))


def check(url: str) -> list[str]:
    problems = []
    with sync_playwright() as pw:
        exe = os.environ.get("CHROMIUM_PATH")
        browser = pw.chromium.launch(**({"executable_path": exe} if exe else {}))
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(f"uncaught: {e}"))
        # Only the site's own files count: a font CDN having a bad minute does
        # not make the site down.
        failed = []
        origin = urlsplit(url)[:2]
        page.on("response", lambda r: failed.append(f"{r.status} {r.url}")
                if r.status >= 400 and urlsplit(r.url)[:2] == origin
                and not r.url.endswith("favicon.ico") else None)

        resp = page.goto(url, wait_until="domcontentloaded", timeout=TIMEOUT_MS)
        if resp is None or not resp.ok:
            return [f"{url} answered {resp.status if resp else 'nothing'}"]

        idx = page.request.get(urljoin(url, "data/tournaments.json"))
        if not idx.ok:
            return [f"data/tournaments.json answered {idx.status}"]
        try:
            index = idx.json()
        except (ValueError, json.JSONDecodeError):
            return ["data/tournaments.json is not valid JSON"]
        if not index:
            return ["data/tournaments.json is empty"]

        want = newest_finished(index)["name"]
        try:
            page.wait_for_function(
                "t => document.body && document.body.innerText.includes(t)",
                arg=want, timeout=TIMEOUT_MS)
        except Exception:
            problems.append(f"the page never showed {want!r}, the newest tournament")
        text = page.evaluate("document.body ? document.body.innerText : ''")
        if len(text) < MIN_TEXT:
            problems.append(f"the page shows only {len(text)} characters of text")
        problems += errors
        problems += [f"request failed: {f}" for f in failed]
        browser.close()
    return problems


def main(target: str) -> int:
    url = serve(target) if os.path.isdir(target) else target
    if not url.endswith("/"):
        url += "/"
    problems = check(url)
    if problems:
        print("FAIL: " + "\n      ".join(problems))
        return 1
    print(f"OK: {url} paints and shows the newest tournament")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "site"))
