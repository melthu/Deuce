"""
Write site/data/meta.json: when this build was made, from which commit, and
the newest result it carries. The live-site monitor (tools/monitor_site.py)
reads it to tell a site that is up but stuck from one that is current.

    python tools/write_meta.py [site/data]
"""
import datetime as dt
import json
import os
import subprocess
import sys


def main(out_dir: str = "site/data") -> int:
    with open(os.path.join(out_dir, "tournaments.json")) as f:
        index = json.load(f)
    played = [e["date"] for e in index if e.get("status") != "upcoming"]
    # The checked-out commit: the publish job checks out main's tip, which may
    # be newer than the commit that triggered the run.
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    meta = {
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": head,
        "tournaments": len(index),
        "latest_tournament_date": max(played) if played else None,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "site/data"))
