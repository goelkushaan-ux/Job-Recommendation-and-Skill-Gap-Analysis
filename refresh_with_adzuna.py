"""
refresh_with_adzuna.py - 2025 snapshot + live Adzuna jobs -> processed/jobs_final.pkl
Run:  python refresh_with_adzuna.py
Safe to re-run: hamesha untouched 2025 copy (processed/jobs_final_2025.pkl) se rebuild karta hai.
"""
import os, shutil
from pathlib import Path
import pandas as pd
import career_utils as cu

BASE = Path(os.environ.get("CAREER_BASE", "."))
PROC = BASE / "processed"
MIN_SKILLS = 2          # description mein kam se kam itne skills mile tabhi job rakho

final_f, base_f = PROC / "jobs_final.pkl", PROC / "jobs_final_2025.pkl"
if not base_f.exists():                       # pehli baar: original 2025 pkl ki copy
    shutil.copy2(final_f, base_f)
    print("backup saved:", base_f.name)

old = pd.read_pickle(base_f)
vocab = cu.load_vocab(PROC / "skill_vocab_final.pkl")
extractor = cu.SkillExtractor(vocab)

live = cu.load_adzuna(BASE / "adzuna" / "raw", extractor)
print(f"adzuna jobs after cleaning/dedupe: {len(live):,}")

RECENT_DAYS = 120
cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=RECENT_DAYS)
live = live[live["created"] >= cutoff]
print(f"posted in last {RECENT_DAYS} days: {len(live):,}")

live = live[live["n_skills_txt"] >= MIN_SKILLS].copy()
print(f"with >= {MIN_SKILLS} skills found: {len(live):,}")

# app wale schema mein map karo
is_core = ~live["family"].isin([cu.OTHER, cu.AMBIG])
live["skills_list"] = live["skills_txt"]
live["family_final"] = live["family"]
live["family_source"] = ["rule" if x else "unclear" for x in is_core]
live["experience"] = None                     # Adzuna mein experience nahi hota

# 2025 data ke saath duplicate hatao (title + company + city)
def key(d):
    f = lambda c: d[c].fillna("").astype(str).str.lower().str.strip()
    return f("title") + "|" + f("companyName") + "|" + f("city")

live = live[~key(live).isin(set(key(old)))]
print(f"after removing overlap with 2025 data: {len(live):,}")

new = pd.concat([old, live], ignore_index=True, sort=False)
new.to_pickle(final_f)

print("\nsaved jobs_final.pkl", new.shape)
print("live family_source:\n", live["family_source"].value_counts().to_string())
print("live top families:\n", live.loc[is_core[live.index], "family_final"].value_counts().head(8).to_string())
print("live date range:", live["created"].min(), "->", live["created"].max())