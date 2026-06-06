"""
======================================================
  Tech Stack Recommender — TF-IDF + Cosine Similarity
======================================================
Pipeline:
  1. Ingest  → Load dataset + collect user skills
  2. Score   → TF-IDF vectorization + cosine similarity
  3. Sort    → Rank job roles by similarity score
  4. Filter  → Return Top-3 with overlapping skills
======================================================
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────
# Always resolve the CSV relative to THIS script file, not the shell CWD
DATASET_PATH = Path(__file__).parent / "raw_skills.csv"
TOP_N        = 3
MIN_SKILLS   = 3

BANNER = """
╔══════════════════════════════════════════════╗
║       🚀 Tech Stack Recommender v1.0         ║
║   TF-IDF + Cosine Similarity Engine          ║
╚══════════════════════════════════════════════╝
"""

DIVIDER = "─" * 48


# ─────────────────────────────────────────────
#  Step 1 — Ingestion
# ─────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the job-role dataset."""
    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()           # strip whitespace from headers
        df["skills"] = df["skills"].fillna("").str.strip()
        df["job_role"] = df["job_role"].str.strip()
        if df.empty:
            raise ValueError("Dataset is empty.")
        return df
    except FileNotFoundError:
        print(f"[ERROR] Dataset not found at '{path}'.")
        print("        Make sure raw_skills.csv is in the same folder.")
        sys.exit(1)


def get_user_skills() -> str:
    """
    Prompt the user for comma-separated skills.
    Re-prompts until at least MIN_SKILLS are entered.
    Returns a space-joined string ready for TF-IDF.
    """
    while True:
        raw = input(f"Enter your skills (comma-separated, at least {MIN_SKILLS}): ").strip()
        if not raw:
            print(f"  ⚠  Please enter at least {MIN_SKILLS} skills.\n")
            continue

        skills = [s.strip() for s in raw.split(",") if s.strip()]
        if len(skills) < MIN_SKILLS:
            print(f"  ⚠  You entered {len(skills)} skill(s). "
                  f"Please enter at least {MIN_SKILLS}.\n")
            continue

        return skills           # list of clean skill strings


# ─────────────────────────────────────────────
#  Step 2 — Scoring (TF-IDF + Cosine Similarity)
# ─────────────────────────────────────────────
def compute_similarity(df: pd.DataFrame, user_skills: list[str]) -> pd.DataFrame:
    """
    Vectorise all job-role skill strings + user skill string,
    then compute cosine similarity of user vs every job role.
    """
    user_doc = " ".join(user_skills)

    # Combine for joint TF-IDF fitting
    all_docs = df["skills"].tolist() + [user_doc]

    vectorizer   = TfidfVectorizer(token_pattern=r"(?u)\b[\w\+\#\.]+\b")
    tfidf_matrix = vectorizer.fit_transform(all_docs)

    user_vector  = tfidf_matrix[-1]          # last row = user
    job_vectors  = tfidf_matrix[:-1]

    scores = cosine_similarity(user_vector, job_vectors).flatten()
    df = df.copy()
    df["similarity_score"] = scores
    return df, vectorizer


# ─────────────────────────────────────────────
#  Step 3 + 4 — Sort & Filter with overlap info
# ─────────────────────────────────────────────
def find_overlapping_skills(user_skills: list[str], job_skills_str: str) -> list[str]:
    """Return skills that appear in both user list and a job's skill string."""
    job_set  = {s.lower() for s in job_skills_str.split()}
    overlaps = [s for s in user_skills if s.lower() in job_set]
    return overlaps


def get_top_recommendations(df: pd.DataFrame, user_skills: list[str], n: int = TOP_N):
    """Sort by similarity score, return top-N rows with overlap annotation."""
    ranked = df.sort_values("similarity_score", ascending=False).head(n).copy()
    ranked["overlapping_skills"] = ranked["skills"].apply(
        lambda s: find_overlapping_skills(user_skills, s)
    )
    return ranked


# ─────────────────────────────────────────────
#  Display Results
# ─────────────────────────────────────────────
def display_results(top_df: pd.DataFrame, user_skills: list[str]) -> None:
    """Pretty-print the top recommendations."""
    print(f"\n{DIVIDER}")
    print(f"  Your skills  : {', '.join(user_skills)}")
    print(f"{DIVIDER}\n")

    # No-match guard
    if top_df["similarity_score"].max() == 0:
        print("  😕  No matching job roles found for your skills.")
        print("      Try adding more relevant technical keywords.")
        return

    medal = ["🥇", "🥈", "🥉"]
    print("  🎯  Top Career Path Recommendations\n")

    for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
        score_bar = "█" * int(row["similarity_score"] * 20)
        icon      = medal[rank - 1] if rank <= 3 else f"#{rank}"

        print(f"  {icon}  {rank}. {row['job_role']}")
        print(f"       Match Score : {row['similarity_score']:.2%}  {score_bar}")

        if row["overlapping_skills"]:
            print(f"       Matched on  : {', '.join(row['overlapping_skills'])}")
        else:
            print(f"       Matched on  : (indirect / partial vocabulary overlap)")
        print()

    print(DIVIDER)
    print("  💡 Tip: Add more skills to improve recommendation accuracy.")
    print(f"{DIVIDER}\n")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────
def main():
    print(BANNER)

    # ── Step 1: Load data & get input ──
    df           = load_dataset(DATASET_PATH)
    user_skills  = get_user_skills()

    # ── Step 2: Compute similarity ──
    print("\n  ⚙  Analysing your skills …\n")
    df_scored, _ = compute_similarity(df, user_skills)

    # ── Steps 3 & 4: Sort, filter, display ──
    top_results  = get_top_recommendations(df_scored, user_skills, n=TOP_N)
    display_results(top_results, user_skills)


if __name__ == "__main__":
    main()
