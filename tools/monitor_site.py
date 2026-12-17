"""
Check the live site from the outside, the way a visitor meets it.

    python tools/monitor_site.py https://melthu.github.io/deuce/

Run every two hours by .github/workflows/monitor.yml, which opens a "Live site
check failed" issue with whatever this prints and closes it once a check
passes. It catches what the publish job cannot see about itself:

* the page is down, blank or throwing errors (tools/smoke_site.py);
* the deploy is stuck - meta.json is older than MAX_AGE_HOURS, so no publish
  has succeeded for several scheduled runs in a row;
* the data is stuck - no scheduled refresh has succeeded for MAX_REFRESH_HOURS
  (the scrape-and-retrain job, not the deploy);
* the site is behind the repo - main has data or model commits the live build
  does not include, hours after they landed.

Exits 1 with one line per problem; GITHUB_REPOSITORY and GH_TOKEN enable the
checks that ask GitHub.
"""
import datetime as dt
import os
import sys
from urllib.parse import urljoin

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smoke_site  # noqa: E402

MAX_AGE_HOURS = 12        # publishes run every 3 hours
MAX_REFRESH_HOURS = 30    # the full refresh runs daily at 06:00 UTC
BEHIND_GRACE_HOURS = 6    # a data commit has this long to reach the site
MIN_TOURNAMENTS = 180
WORKFLOW = "update-data.yml"


def _age_hours(stamp: str, now: dt.datetime) -> float:
    t = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    return (now - t).total_seconds() / 3600


def check_payload(url: str, now: dt.datetime) -> tuple[list[str], dict | None]:
    problems, meta = [], None
    r = requests.get(urljoin(url, "data/meta.json"), timeout=30)
    if r.status_code != 200:
        problems.append(f"data/meta.json answered {r.status_code}")
    else:
        meta = r.json()
        age = _age_hours(meta["generated_at"], now)
        if age > MAX_AGE_HOURS:
            problems.append(f"the live build is {age:.0f} hours old "
                            f"(built {meta['generated_at']}); publishes have been failing")
    r = requests.get(urljoin(url, "data/tournaments.json"), timeout=30)
    if r.status_code != 200:
        problems.append(f"data/tournaments.json answered {r.status_code}")
    elif len(r.json()) < MIN_TOURNAMENTS:
        problems.append(f"the live index lists only {len(r.json())} tournaments")
    return problems, meta


def check_github(repo: str, token: str, meta: dict | None,
                 now: dt.datetime) -> list[str]:
    api = f"https://api.github.com/repos/{repo}"
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}",
                      "Accept": "application/vnd.github+json"})
    problems = []

    runs = s.get(f"{api}/actions/workflows/{WORKFLOW}/runs",
                 params={"event": "schedule", "status": "success", "per_page": 50},
                 timeout=30).json().get("workflow_runs", [])
    # Light runs skip the scrape's retrain but still scrape, so any scheduled
    # success means the data was refreshed.
    if not runs:
        problems.append("no successful scheduled refresh on record")
    else:
        age = _age_hours(runs[0]["updated_at"], now)
        if age > MAX_REFRESH_HOURS:
            problems.append(f"the last successful scheduled refresh was {age:.0f} hours "
                            f"ago ({runs[0]['html_url']})")

    if meta and meta.get("commit"):
        latest = []
        for path in ("data", "models"):
            c = s.get(f"{api}/commits", params={"sha": "main", "path": path, "per_page": 1},
                      timeout=30).json()
            if c:
                latest.append(c[0])
        for c in latest:
            sha, when = c["sha"], c["commit"]["committer"]["date"]
            if _age_hours(when, now) < BEHIND_GRACE_HOURS:
                continue
            cmp = s.get(f"{api}/compare/{sha}...{meta['commit']}", timeout=30).json()
            # "ahead"/"identical": the live build's commit contains this one.
            if cmp.get("status") not in ("ahead", "identical"):
                problems.append(f"the live site is missing commit {sha[:7]} "
                                f"(\"{c['commit']['message'].splitlines()[0]}\", {when})")
    return problems


def main(url: str) -> int:
    if not url.endswith("/"):
        url += "/"
    now = dt.datetime.now(dt.timezone.utc)
    problems = []
    try:
        payload_problems, meta = check_payload(url, now)
        problems += payload_problems
    except (requests.RequestException, ValueError, KeyError) as e:
        problems.append(f"could not read the payload: {e}")
        meta = None
    problems += smoke_site.check(url)
    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN")
    if repo and token:
        try:
            problems += check_github(repo, token, meta, now)
        except (requests.RequestException, ValueError, KeyError) as e:
            problems.append(f"could not ask GitHub about runs: {e}")
    if problems:
        print("\n".join(f"- {p}" for p in problems))
        return 1
    print(f"OK: {url} is up, current, and in step with main")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "https://melthu.github.io/deuce/"))
