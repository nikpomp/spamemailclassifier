# SpamShield Email Classifier

Classifies email as legitimate, spam or fraud. Paste a message, or connect Gmail to scan recent mail.

**Stack:** Python, Flask, scikit-learn, SQLite, Gmail API, optional Gemini or OpenAI, pytest, GitHub Actions

## Results

Trained on the [SpamAssassin public corpus](https://spamassassin.apache.org/old/publiccorpus/): 5,655 emails after removing duplicates, with 1,131 kept back for testing.

| Version | Spam caught | Real mail wrongly flagged | Precision |
|---|---|---|---|
| Original (12 example sentences and rules) | 56.0% | 49.9% | 30.3% |
| Naive Bayes | 91.1% | 1.6% | 95.7% |
| **Current app (logistic regression and rules)** | **93.4%** | **0.7%** | **98.0%** |

The cut-off was chosen on training data to limit false alarms, because losing a real email is worse than seeing one spam.

**Limits:** the corpus dates from 2002 to 2005, so modern spam will be harder. It has no fraud labels, so the fraud category comes from hand-written rules and its accuracy is not measured.

## How it works

`train.py` fits TF-IDF and logistic regression, then saves the weights to `model.json`. `classifier.py` applies them in plain Python, so the web app does not need scikit-learn. Rules then separate fraud from ordinary spam.

To retrain, unpack the corpus archives into one folder and run:

```bash
pip install -r requirements.txt -r requirements-train.txt
python train.py path/to/corpus
python -m pytest
```

## Run locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

Open `http://127.0.0.1:5000`.

Register an account on the first screen, then log in.

## Enable Gemini or OpenAI

1. Copy `.env.example` to `.env`
2. Fill keys
3. Set:
   - `USE_EXTERNAL_AI=true`
   - `AI_PROVIDER=gemini` or `openai`

This sends the email text to that provider. If the call fails or the key is missing, the app uses the local model.

## Connect real Gmail inbox

Create Google OAuth Web credentials and set:
- `GMAIL_CLIENT_ID`
- `GMAIL_CLIENT_SECRET`
- `GMAIL_REDIRECT_URI` (example: `https://your-app.onrender.com/gmail/callback`)

In Google Cloud OAuth settings, add the same redirect URI.
Then use **Connect Gmail** from the dashboard and run **Scan Latest Gmail Emails**.

## Deploy online (Render)

This repo includes `render.yaml` for one-click Blueprint deploy.

1. Open [Render Blueprint](https://dashboard.render.com/blueprint/new)
2. Connect your GitHub and select this repo
3. Add `GEMINI_API_KEY` when prompted
4. Deploy

Service will use:
- Build: `pip install -r requirements.txt`
- Start: `gunicorn app:app --bind 0.0.0.0:$PORT`

Note: free instances can sleep. Add a persistent disk if you want `emails.db` kept across restarts.
