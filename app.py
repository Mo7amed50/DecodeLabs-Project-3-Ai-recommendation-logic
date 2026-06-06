"""
Flask web server for the Tech Stack Recommender UI.
Exposes two endpoints:
  GET  /             → serves the HTML page
  POST /recommend    → accepts JSON {"skills": [...]} → returns top-N matches
"""

from pathlib import Path
from flask import Flask, request, jsonify, render_template

# Reuse the core engine functions from recommender.py
from recommender import load_dataset, compute_similarity, get_top_recommendations, DATASET_PATH, TOP_N

app = Flask(__name__)

# Pre-load dataset once at startup (fast repeated requests)
df_global = load_dataset(DATASET_PATH)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    data = request.get_json(silent=True)
    if not data or "skills" not in data:
        return jsonify({"error": "No skills provided."}), 400

    user_skills = [s.strip() for s in data["skills"] if s.strip()]

    if len(user_skills) < 3:
        return jsonify({"error": f"Please enter at least 3 skills. You provided {len(user_skills)}."}), 400

    df_scored, _ = compute_similarity(df_global, user_skills)
    top = get_top_recommendations(df_scored, user_skills, n=TOP_N)

    if top["similarity_score"].max() == 0:
        return jsonify({"error": "No matching roles found. Try more specific technical keywords."}), 200

    results = []
    for rank, (_, row) in enumerate(top.iterrows(), start=1):
        results.append({
            "rank":              rank,
            "job_role":          row["job_role"],
            "score":             round(float(row["similarity_score"]) * 100, 1),
            "overlapping":       row["overlapping_skills"],
        })

    return jsonify({"results": results, "user_skills": user_skills})


if __name__ == "__main__":
    print("\n🚀  Tech Stack Recommender UI")
    print("   Open → http://127.0.0.1:5000\n")
    app.run(debug=True)
