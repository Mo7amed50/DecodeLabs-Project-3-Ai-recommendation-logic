# 🤖 Tech Stack Recommender
### AI Recommendation Logic — DecodeLabs Project 3

A content-based filtering recommendation engine that maps a user's skills to the most relevant tech career paths using **TF-IDF vectorization** and **Cosine Similarity**.

---

## 📌 Project Overview

This project shifts from passive classification to **active prediction** — given a user's current skills, the system recommends the top 3 most aligned job roles from a structured dataset.

Built as part of the **DecodeLabs AI Internship (Batch 2026)** — Project 3: AI Recommendation Logic.

---

## 🧠 How It Works

The engine follows a strict **4-step pipeline**:

```
User Input (3+ skills)
        ↓
 [1] Ingestion    — Capture user skill profile
        ↓
 [2] Scoring      — TF-IDF vectorization + Cosine Similarity
        ↓
 [3] Sorting      — Rank all job roles by similarity score
        ↓
 [4] Filtering    — Return Top-N highest scoring matches
```

### Why TF-IDF + Cosine Similarity?
- **TF-IDF** weights specific/rare skills higher than generic ones — so "TensorFlow" matters more than "Python"
- **Cosine Similarity** measures the angle between vectors, making it invariant to profile size — a fair comparison regardless of how many skills a user enters

---

## 📁 Project Structure

```
tech-stack-recommender/
├── recommender.py      # Main recommendation engine
├── raw_skills.csv      # Dataset: 20 job roles with skill tags
├── requirements.txt    # Dependencies
└── README.md
```

---

## ⚙️ Setup & Run

**1. Clone the repository**
```bash
git clone https://github.com/Mo7amed50/tech-stack-recommender.git
cd tech-stack-recommender
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the recommender**
```bash
python recommender.py
```

---

## 💻 Sample Output

```
=======================================================
  🤖  TECH STACK RECOMMENDER
  AI Recommendation Logic — DecodeLabs Project 3
=======================================================

  💡  Enter your skills to get matched career paths
=======================================================

  Skills (comma-separated, min 3): Python, TensorFlow, Deep Learning

  ✅  Profile built with 3 skills:
      Python, TensorFlow, Deep Learning

  ⏳  Running similarity engine...

=======================================================
  🎯  Top 3 Recommended Career Paths
=======================================================

  🥇  ML Engineer
      Match Score : 87.34%
      Matched On  : Deep Learning, Python, Tensorflow

  🥈  AI Research Scientist
      Match Score : 61.20%
      Matched On  : Deep Learning, Python

  🥉  Computer Vision Engineer
      Match Score : 54.78%
      Matched On  : Deep Learning, Python, Tensorflow

=======================================================
```

---

## 🔍 Key Concepts Demonstrated

| Concept | Implementation |
|---|---|
| Content-Based Filtering | Matching user profile to item attributes |
| TF-IDF Weighting | `TfidfVectorizer` from scikit-learn |
| Cosine Similarity | `cosine_similarity` from scikit-learn |
| Cold Start Handling | Minimum 3 skills enforced at input |
| IPO Architecture | Ingestion → Process → Output pipeline |

---

## 🗂️ Dataset

`raw_skills.csv` contains 20 job roles across domains including:
Data Science, ML Engineering, DevOps, Cloud, Backend, Frontend, Cybersecurity, NLP, Computer Vision, and more.

Each role has a curated set of skill tags that form the basis of the recommendation vocabulary.

---

## 👤 Author

**Mohammed Mahmoud**
- 📧 m.mahmoud15004@gmail.com
- 💼 [LinkedIn](https://linkedin.com/in/mohamed-mahmoud-ai)
- 🐙 [GitHub](https://github.com/Mo7amed50)

---

## 📄 License

MIT License — free to use and modify.
