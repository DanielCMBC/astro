"""Refresh the committed full default-solution catalogue.

    python scripts/sync_full_catalog.py [--out PATH]

The online half of the full-catalogue explorer, and the only place it
reaches the NASA Exoplanet Archive::

    ps where default_flag = 1  ->  validate  ->  atomic write  ->  provenance

It runs the same documented query as the vertical-slice snapshot
(``data/nasa_archive.py``, ``SolutionPolicy.DEFAULT_SOLUTION``) with the same
columns, so every row is one self-consistent published solution and the
loader needs no new code path. Only the scope differs: every host instead of
six.

Nothing in the application calls it. The explorer reads the committed file
this writes, so startup and rendering perform no network access. A refresh
that fails - no connectivity, a truncated download, a validation failure -
leaves the previous snapshot in place.

Run it deliberately, check the diff, and commit the result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astro_explorer.app.vertical_slice import FULL_SNAPSHOT  # noqa: E402
from astro_explorer.data.nasa_archive import (  # noqa: E402
    SolutionPolicy,
    build_query,
    fetch_catalog,
)
from astro_explorer.data.synchronizer import validate_catalog  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / FULL_SNAPSHOT)
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)

    policy = SolutionPolicy.DEFAULT_SOLUTION
    print("querying {0} ...".format(policy.table))
    frame = fetch_catalog(policy, timeout=args.timeout)
    print("received {0} rows, {1} hosts".format(len(frame), frame["hostname"].nunique()))

    report = validate_catalog(frame, policy)
    print(report.summary())
    if not report.ok:
        print("validation failed; the existing snapshot was left in place", file=sys.stderr)
        return 1

    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = out.with_suffix(out.suffix + ".tmp")
    frame.to_csv(staged, index=False, lineterminator="\n")
    data = staged.read_bytes()
    os.replace(staged, out)

    provenance = {
        "file": out.name,
        "source": "NASA Exoplanet Archive TAP",
        "table": policy.table,
        "solution_policy": policy.value,
        "query": build_query(policy).adql,
        "retrieved_utc": frame.attrs.get("retrieved"),
        "rows": int(len(frame)),
        "planets": int(frame["pl_name"].nunique()),
        "hosts": int(frame["hostname"].nunique()),
        "sha256": hashlib.sha256(data).hexdigest(),
        "validation_warnings": list(report.warnings),
    }
    sidecar = out.with_suffix(".provenance.json")
    sidecar.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("wrote {0} and {1}".format(out, sidecar.name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
