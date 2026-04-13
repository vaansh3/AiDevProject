import os, sys, time, sqlite3
import requests, pandas as pd
from tqdm import tqdm
from datasets import load_dataset

# ── Auth ──────────────────────────────────────────────────────────────────────
TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
if not TOKEN:
    sys.exit("\n  ERROR: GITHUB_TOKEN not set.\n  Run: export GITHUB_TOKEN=ghp_your_token_here\n")

HEADERS = {"Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Authorization": f"Bearer {TOKEN}"}

def check_rate_limit():
    core = requests.get("https://api.github.com/rate_limit", headers=HEADERS, timeout=10).json()["resources"]["core"]
    reset_in = max(core["reset"] - int(time.time()), 0)
    print(f"  GitHub API authenticated  : yes")
    print(f"  Rate limit remaining      : {core['remaining']:,} / 5,000")
    print(f"  Resets in                 : {reset_in // 60}m {reset_in % 60}s")
    return core["remaining"]

def fetch_email(login, cache):
    if login in cache:
        return cache[login]
    r = requests.get(f"https://api.github.com/users/{login}",
                    headers=HEADERS, 
                    timeout=10)
    if r.status_code == 403:
        wait = max(int(r.headers.get("X-RateLimit-Reset", time.time() + 61)) - int(time.time()), 5)
        tqdm.write(f"\n  [rate-limit] sleeping {wait}s …")
        time.sleep(wait)
    cache[login] = r.json().get("email") if r.status_code == 200 else None
    return cache[login]

# ══════════════════════════════════════════════════════════════════════════════
# TASK 1 — Filter refactor PRs
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 60)
print("TASK 1 — Filter refactor PRs from pr_task_type")
print("=" * 60)

print("\nLoading pr_task_type …")
ptt = load_dataset("hao-li/AIDev", "pr_task_type", split="train").to_pandas()
print(f"  Total rows              : {len(ptt):,}")
print(f"  Unique type values      : {sorted(ptt['type'].dropna().unique())}")

refactor_tasks = ptt[ptt["type"].str.contains("refactor", case=False, na=False)].copy()
print(f"  Refactor entries found  : {len(refactor_tasks):,}")

print("\nLoading all_pull_request …")
all_pr = load_dataset("hao-li/AIDev", "all_pull_request", split="train").to_pandas()
refactor_prs = refactor_tasks.merge(all_pr, on="id", how="left", suffixes=("_task", "_pr"))

if "agent_task" in refactor_prs.columns:
    refactor_prs["agent"] = refactor_prs["agent_task"].fillna(refactor_prs.get("agent_pr", pd.NA))
    refactor_prs.drop(columns=[c for c in ("agent_task", "agent_pr") if c in refactor_prs.columns], inplace=True)

refactor_pr_ids = set(refactor_prs["id"])
print(f"  Refactor PRs after join : {len(refactor_prs):,}")

# ══════════════════════════════════════════════════════════════════════════════
# TASK 2 — Mine reviewer emails
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TASK 2 — Mine reviewer emails via GitHub API (Option B)")
print("=" * 60)

print()
remaining = check_rate_limit()

print("\nLoading pr_reviews …")
pr_reviews = load_dataset("hao-li/AIDev", "pr_reviews", split="train").to_pandas()
refactor_reviews = pr_reviews[
    pr_reviews["pr_id"].isin(refactor_pr_ids) &
    (pr_reviews["user_type"] == "User") &
    pr_reviews["user"].notna()
].copy()

unique_reviewers = sorted(refactor_reviews["user"].unique())
total_reviewers  = len(unique_reviewers)
print(f"  Review rows             : {len(refactor_reviews):,}")
print(f"  Unique reviewer logins  : {total_reviewers:,}")

if remaining < total_reviewers:
    print(f"\n  WARNING: only {remaining} API calls remaining but {total_reviewers} reviewers to look up.")
    print(f"  The script will pause automatically if rate-limited and resume.\n")

# ── Fetch emails ──────────────────────────────────────────────────────────────
print(f"\nFetching emails for {total_reviewers} unique reviewers …\n")
cache, found_count, null_count = {}, 0, 0

with tqdm(unique_reviewers, desc="  Querying GitHub", unit="user",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]") as pbar:
    for login in pbar:
        email = fetch_email(login, cache)
        if email: found_count += 1
        else:     null_count  += 1
        pbar.set_postfix(found=found_count, null=null_count, refresh=False)
        time.sleep(0.05)

print(f"\n  {'─'*40}")
print(f"  Reviewers queried         : {total_reviewers:,}")
print(f"  Emails found              : {found_count:,}  ({found_count/total_reviewers*100:.1f}%)")
print(f"  No public email (null)    : {null_count:,}  ({null_count/total_reviewers*100:.1f}%)")
print(f"  {'─'*40}")

if found_count:
    print(f"\n  Reviewers with emails:")
    for login, email in sorted(cache.items()):
        if email: print(f"    {login:<30} {email}")

# ── Build dataframes ──────────────────────────────────────────────────────────
refactor_reviews["email"] = refactor_reviews["user"].map(cache)
reviewer_email_df = (
    refactor_reviews[["pr_id", "id", "user", "user_type", "state", "submitted_at", "body", "email"]]
    .rename(columns={"id": "review_id", "user": "reviewer_login"})
    .reset_index(drop=True)
)

agg = (reviewer_email_df.groupby("pr_id")
    .agg(reviewer_logins=("reviewer_login", lambda s: "|".join(s.dropna().unique())),
            reviewer_emails=("email",          lambda s: "|".join(s.dropna().unique())),
            reviewer_count =("reviewer_login", "nunique"))
    .reset_index().rename(columns={"pr_id": "id"}))
refactor_prs = refactor_prs.merge(agg, on="id", how="left")

# ══════════════════════════════════════════════════════════════════════════════
# Export
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Exporting …")
print("=" * 60)

refactor_prs.to_csv("refactor_prs.csv", index=False)
reviewer_email_df.to_csv("reviewer_emails.csv", index=False)
print(f"\n  refactor_prs.csv      → {len(refactor_prs):,} rows")
print(f"  reviewer_emails.csv   → {len(reviewer_email_df):,} rows")

with sqlite3.connect("aidev_refactor.db") as con:
    refactor_prs.to_sql("refactor_pull_requests", con, if_exists="replace", index=False)
    reviewer_email_df.to_sql("reviewer_emails",   con, if_exists="replace", index=False)
    (reviewer_email_df[["pr_id", "reviewer_login", "email"]].drop_duplicates()
    .to_sql("refactor_pr_reviewer_map", con, if_exists="replace", index=False))
    for idx in ["CREATE INDEX IF NOT EXISTS idx_pr_id ON refactor_pull_requests(id)",
                "CREATE INDEX IF NOT EXISTS idx_rv_pr ON reviewer_emails(pr_id)",
                "CREATE INDEX IF NOT EXISTS idx_rv_lg ON reviewer_emails(reviewer_login)"]:
        con.execute(idx)
    con.commit()
print(f" aidev_refactor.db     → tables: refactor_pull_requests, reviewer_emails, refactor_pr_reviewer_map")

# ══════════════════════════════════════════════════════════════════════════════
# Final Summary
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"  Refactor PRs                       : {len(refactor_prs):,}")
print(f"  PRs with >= 1 reviewer             : {refactor_prs['reviewer_count'].gt(0).sum():,}")
print(f"  Total reviewer-PR rows             : {len(reviewer_email_df):,}")
print(f"  Unique reviewers queried           : {total_reviewers:,}")
print(f"  Emails found (public profile)      : {found_count:,}  ({found_count/total_reviewers*100:.1f}%)")
print(f"  No public email                    : {null_count:,}  ({null_count/total_reviewers*100:.1f}%)")
print(f"  Unique emails in reviewer_emails   : {reviewer_email_df['email'].dropna().nunique():,}")
print("=" * 60)