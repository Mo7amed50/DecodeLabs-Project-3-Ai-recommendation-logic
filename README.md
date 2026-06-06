# Tech Stack Recommender

A simple Flask-based career recommendation app that uses TF-IDF and cosine similarity to match input skills against pre-defined job-role skill profiles.

## Features

- Web UI built with Flask and vanilla JavaScript
- Skill suggestions and tag-based entry
- TF-IDF vectorization of job-role skill sets
- Cosine similarity ranking for top career matches
- Interactive result cards with matched skill highlights

## Project Structure

- `app.py` — Flask application and API endpoint
- `recommender.py` — recommendation engine using TF-IDF and cosine similarity
- `raw_skills.csv` — dataset of job roles and skill profiles
- `templates/index.html` — frontend interface

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python app.py
```

4. Open your browser at `http://127.0.0.1:5000`

## Notes

- Update `raw_skills.csv` to add or modify roles and skill profiles.
- The app requires at least 3 skills to compute recommendations.

## License

This project does not include a license file by default. Add one if you want to make the repository open source.
