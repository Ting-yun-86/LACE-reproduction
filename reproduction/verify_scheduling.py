"""Check only the Scheduling family listed in the LACE README."""
from collections import defaultdict
from importlib import import_module
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCHEDULING = (
    "aircraft_landing",
    "common_due_date_scheduling",
    "crew_scheduling",
    "flow_shop_scheduling",
    "hybrid_reentrant_shop_scheduling",
    "job_shop_scheduling",
    "open_shop_scheduling",
)


def main():
    manifest = json.loads((ROOT / "instances.json").read_text(encoding="utf-8"))
    total = verified = 0
    for slug in SCHEDULING:
        spec = import_module(f"problems.{slug}.spec")
        entries = manifest[slug]
        if not entries:
            raise ValueError(f"Empty manifest for {slug}")
        files = defaultdict(list)
        for entry in entries:
            files[entry["file"]].append(entry.get("case_idx", 0))
        count = 0
        for filename, indices in files.items():
            path = ROOT / "problems" / slug / "instances" / filename
            # Match the official verifier: load each file once and check case offsets.
            cases = spec._cfg.load_data(str(path))
            n = len(cases) if isinstance(cases, list) else int(cases is not None)
            for i in indices:
                if not isinstance(i, int) or not 0 <= i < n:
                    raise ValueError(f"{path}::{i} out of range (count={n})")
                count += 1
            del cases
        print(f"{slug:40s} {count:5d}/{len(entries)} cases in {len(files)} files")
        total += len(entries)
        verified += count
    print(f"Scheduling: {len(SCHEDULING)} problems, {verified}/{total} cases verified.")


if __name__ == "__main__":
    main()
