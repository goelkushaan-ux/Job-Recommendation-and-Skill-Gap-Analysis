import json, shutil
from pathlib import Path

A = Path("adzuna")          # aaj ka (naya) data
O = A / "adzuna"            # purana data (nested)

old_log = json.loads((O / "call_log.json").read_text())
old_seen = set(json.loads((O / "seen_ids.json").read_text()))

# 1. call log aur seen ids merge
log = json.loads((A / "call_log.json").read_text()) + old_log
seen = set(json.loads((A / "seen_ids.json").read_text())) | old_seen
(A / "call_log.json").write_text(json.dumps(log))
(A / "seen_ids.json").write_text(json.dumps(sorted(seen)))

# 2. aaj ki file se wo jobs hatao jo purane data mein pehle se hain
today_f = A / "raw" / "2026-12-09.jsonl"
rows = [l for l in today_f.read_text(encoding="utf-8").splitlines()
        if l.strip() and str(json.loads(l).get("id")) not in old_seen]
today_f.write_text("\n".join(rows) + "\n", encoding="utf-8")

# 3. purani raw files copy karo (same naam ho toh skip)
for f in (O / "raw").glob("*.jsonl"):
    dest = A / "raw" / f.name
    if not dest.exists():
        shutil.copy2(f, dest)

print(f"merged: {len(log)} calls logged, {len(seen):,} unique ids, {len(rows)} genuinely new jobs today")