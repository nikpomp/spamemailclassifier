import os
import re
import sqlite3
import json
import urllib.request
import urllib.error
import base64
from datetime import datetime
from pathlib import Path

from flask import Flask, flash, g, redirect, render_template, request, session, url_for
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build
from werkzeug.security import check_password_hash, generate_password_hash

from classifier import MODEL_PATH, SpamModel

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "emails.db"

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")
USE_EXTERNAL_AI = os.environ.get("USE_EXTERNAL_AI", "false").lower() == "true"
GMAIL_SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]

SPAM_MODEL = SpamModel.load() if MODEL_PATH.exists() else None
DEMO_EMAIL_CASES = [
    {
        "title": "Fraud Example: Fake Security Alert",
        "sender": "security@account-protect-center.net",
        "subject": "Urgent: Verify your account now",
        "body": "Your account is suspended. Click here to reset your password immediately!!! http://secure-now-check.com",
    },
    {
        "title": "Spam Example: Prize Bait",
        "sender": "promo@mega-prize-cash.com",
        "subject": "Congratulations! Claim your lottery reward",
        "body": "You won free money today. Click here now to claim your prize and cashback.",
    },
    {
        "title": "Legitimate Example: Team Update",
        "sender": "manager@company.com",
        "subject": "Project meeting notes for Monday",
        "body": "Please review the meeting agenda and share updates before tomorrow's sync.",
    },
]


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = get_db()
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS emails (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            sender TEXT NOT NULL,
            subject TEXT NOT NULL,
            body TEXT NOT NULL,
            category TEXT NOT NULL,
            risk_score INTEGER NOT NULL,
            reasons TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS gmail_tokens (
            user_id INTEGER PRIMARY KEY,
            token_json TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )
    db.commit()


def classify_email(sender: str, subject: str, body: str, model: SpamModel | None = None):
    """Combine the trained spam model with rules that look for fraud patterns."""
    model = model or SPAM_MODEL
    text = f"{sender} {subject} {body}".lower()
    score = 0
    reasons = []

    fraud_keywords = [
        ("urgent", 12, "Urgency language detected"),
        ("verify your account", 25, "Account verification bait detected"),
        ("bank", 10, "Banking context detected"),
        ("suspended", 18, "Threat-style language detected"),
        ("reset your password", 20, "Password reset lure detected"),
        ("wire transfer", 30, "Wire-transfer fraud pattern detected"),
        ("gift card", 22, "Gift card payment request detected"),
        ("crypto", 12, "Crypto payment language detected"),
        ("click here", 12, "Suspicious click prompt detected"),
        ("lottery", 18, "Prize/lottery pattern detected"),
        ("free money", 20, "Too-good-to-be-true offer detected"),
        ("social security", 25, "Sensitive data targeting detected"),
    ]

    for keyword, points, reason in fraud_keywords:
        if keyword in text:
            score += points
            reasons.append(reason)

    domain_match = re.search(r"@([a-zA-Z0-9.-]+\.[a-zA-Z]{2,})", sender)
    if domain_match:
        domain = domain_match.group(1).lower()
        trusted_domains = {"gmail.com", "outlook.com", "yahoo.com", "apple.com", "microsoft.com", "amazon.com"}
        if domain not in trusted_domains and any(
            x in text for x in ["bank", "microsoft", "apple id", "amazon support", "security team"]
        ):
            score += 20
            reasons.append("Possible sender impersonation detected")
    else:
        score += 15
        reasons.append("Malformed sender email format")

    suspicious_link_count = len(re.findall(r"http[s]?://", body.lower()))
    if suspicious_link_count >= 2:
        score += 15
        reasons.append("Multiple links detected in email body")

    if len(re.findall(r"[!]{2,}", subject + body)) > 0:
        score += 10
        reasons.append("Aggressive punctuation style detected")

    rule_score = min(score, 100)
    probability, words = model.predict(f"{subject}\n{body}")
    is_spam = probability >= model.threshold
    spam_percent = round(probability * 100)
    reasons.append(f"Model: {spam_percent}% likely spam" + (f"; key words: {', '.join(words)}" if is_spam and words else ""))

    # The model decides whether mail is unwanted. Rules separate fraud from ordinary spam,
    # and catch strong fraud patterns that the model misses.
    if rule_score >= 65 or (is_spam and rule_score >= 40):
        category = "Fraud"
    elif is_spam:
        category = "Spam"
    else:
        category = "Legitimate"
    return category, max(rule_score, spam_percent), " | ".join(reasons), spam_percent, "local"


def _call_gemini(sender: str, subject: str, body: str):
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        return None

    prompt = (
        "Classify this email into one label only: Legitimate, Spam, or Fraud. "
        "Then provide risk_score (0-100), ml_confidence (0-100), and short reason. "
        "Return ONLY JSON with keys: category, risk_score, ml_confidence, reasons.\n\n"
        f"Sender: {sender}\nSubject: {subject}\nBody: {body}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{os.environ.get('GEMINI_MODEL', 'gemini-flash-lite-latest')}:generateContent"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        raw = json.loads(response.read().decode("utf-8"))
    text = raw["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(text)
    parsed["source"] = "gemini"
    return parsed


def _call_openai(sender: str, subject: str, body: str):
    openai_key = os.environ.get("OPENAI_API_KEY")
    if not openai_key:
        return None

    payload = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": (
                    "You classify emails as Legitimate, Spam, or Fraud. "
                    "Return JSON only with keys: category, risk_score, ml_confidence, reasons."
                ),
            },
            {
                "role": "user",
                "content": f"Sender: {sender}\nSubject: {subject}\nBody: {body}",
            },
        ],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {openai_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as response:
        raw = json.loads(response.read().decode("utf-8"))
    parsed = json.loads(raw["choices"][0]["message"]["content"])
    parsed["source"] = "openai"
    return parsed


def external_ai_classify(sender: str, subject: str, body: str):
    if not USE_EXTERNAL_AI:
        return None
    try:
        provider = os.environ.get("AI_PROVIDER", "gemini").lower()
        if provider == "openai":
            return _call_openai(sender, subject, body)
        return _call_gemini(sender, subject, body)
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, ValueError, json.JSONDecodeError):
        return None


def current_user():
    uid = session.get("user_id")
    if not uid:
        return None
    user = get_db().execute("SELECT id, username FROM users WHERE id = ?", (uid,)).fetchone()
    return user


def build_proxy_email(username: str):
    safe_name = re.sub(r"[^a-zA-Z0-9]", "", username.lower()) or "demo"
    return f"{safe_name}.proxy@spammail-demo.test"


def gmail_oauth_config():
    client_id = os.environ.get("GMAIL_CLIENT_ID")
    client_secret = os.environ.get("GMAIL_CLIENT_SECRET")
    redirect_uri = os.environ.get("GMAIL_REDIRECT_URI")
    if not client_id or not client_secret or not redirect_uri:
        return None, None
    config = {
        "web": {
            "client_id": client_id,
            "project_id": "spamshield",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
            "client_secret": client_secret,
            "redirect_uris": [redirect_uri],
        }
    }
    return config, redirect_uri


def save_gmail_token(user_id: int, token_payload: dict):
    get_db().execute(
        """
        INSERT INTO gmail_tokens (user_id, token_json, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET token_json = excluded.token_json, updated_at = excluded.updated_at
        """,
        (user_id, json.dumps(token_payload), datetime.utcnow().isoformat()),
    )
    get_db().commit()


def load_gmail_credentials(user_id: int):
    row = get_db().execute("SELECT token_json FROM gmail_tokens WHERE user_id = ?", (user_id,)).fetchone()
    if not row:
        return None
    token_data = json.loads(row["token_json"])
    creds = Credentials.from_authorized_user_info(token_data, GMAIL_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(GoogleRequest())
        save_gmail_token(
            user_id,
            {
                "token": creds.token,
                "refresh_token": creds.refresh_token,
                "token_uri": creds.token_uri,
                "client_id": creds.client_id,
                "client_secret": creds.client_secret,
                "scopes": creds.scopes,
            },
        )
    return creds


def gmail_connected_for_user(user_id: int):
    row = get_db().execute("SELECT 1 FROM gmail_tokens WHERE user_id = ?", (user_id,)).fetchone()
    return bool(row)


def extract_email_text(payload: dict):
    snippet = payload.get("snippet", "")
    if not payload.get("payload"):
        return snippet
    parts = payload["payload"].get("parts", [])
    for part in parts:
        if part.get("mimeType") == "text/plain":
            data = part.get("body", {}).get("data")
            if data:
                return base64.urlsafe_b64decode(data.encode("utf-8")).decode("utf-8", errors="ignore")
    body_data = payload["payload"].get("body", {}).get("data")
    if body_data:
        return base64.urlsafe_b64decode(body_data.encode("utf-8")).decode("utf-8", errors="ignore")
    return snippet


def fetch_and_classify_gmail(user_id: int, max_results: int = 8):
    creds = load_gmail_credentials(user_id)
    if not creds:
        return []

    service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    response = service.users().messages().list(userId="me", maxResults=max_results).execute()
    messages = response.get("messages", [])
    classified = []
    for item in messages:
        details = service.users().messages().get(userId="me", id=item["id"], format="full").execute()
        headers = {h["name"].lower(): h["value"] for h in details.get("payload", {}).get("headers", [])}
        sender = headers.get("from", "unknown@unknown.com")
        subject = headers.get("subject", "(no subject)")
        body = extract_email_text(details)

        local_category, local_risk_score, local_reasons, local_ml_confidence, source = classify_email(sender, subject, body)
        external = external_ai_classify(sender, subject, body)
        if external:
            category = external.get("category", local_category)
            risk_score = int(external.get("risk_score", local_risk_score))
            ml_confidence = int(external.get("ml_confidence", local_ml_confidence))
            reasons = f"{external.get('reasons', local_reasons)} | Provider: {external.get('source', 'external')}"
            source = external.get("source", source)
        else:
            category = local_category
            risk_score = local_risk_score
            reasons = local_reasons
            ml_confidence = local_ml_confidence

        classified.append(
            {
                "sender": sender,
                "subject": subject,
                "category": category,
                "risk_score": risk_score,
                "ml_confidence": ml_confidence,
                "source": source,
                "reasons": reasons,
            }
        )
    return classified


@app.route("/")
def index():
    user = current_user()
    if user:
        return redirect(url_for("dashboard"))
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if len(username) < 3 or len(password) < 6:
            flash("Username must be 3+ chars and password 6+ chars.")
            return redirect(url_for("register"))

        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, generate_password_hash(password, method="pbkdf2:sha256"), datetime.utcnow().isoformat()),
            )
            db.commit()
            flash("Account created. Please login.")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already exists.")
            return redirect(url_for("register"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = get_db().execute(
            "SELECT id, username, password_hash FROM users WHERE username = ?",
            (username,),
        ).fetchone()

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Invalid username or password.")
            return redirect(url_for("login"))

        session["user_id"] = user["id"]
        flash("Logged in successfully.")
        return redirect(url_for("dashboard"))
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.")
    return redirect(url_for("index"))


@app.route("/gmail/connect")
def gmail_connect():
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    config, redirect_uri = gmail_oauth_config()
    if not config:
        flash("Gmail OAuth is not configured. Add GMAIL_CLIENT_ID, GMAIL_CLIENT_SECRET, and GMAIL_REDIRECT_URI.")
        return redirect(url_for("dashboard"))

    flow = Flow.from_client_config(config, scopes=GMAIL_SCOPES)
    flow.redirect_uri = redirect_uri
    auth_url, state = flow.authorization_url(access_type="offline", include_granted_scopes="true", prompt="consent")
    session["gmail_oauth_state"] = state
    return redirect(auth_url)


@app.route("/gmail/callback")
def gmail_callback():
    user = current_user()
    if not user:
        return redirect(url_for("login"))

    config, redirect_uri = gmail_oauth_config()
    if not config:
        flash("Missing Gmail OAuth configuration.")
        return redirect(url_for("dashboard"))

    state = session.get("gmail_oauth_state")
    flow = Flow.from_client_config(config, scopes=GMAIL_SCOPES, state=state)
    flow.redirect_uri = redirect_uri
    flow.fetch_token(authorization_response=request.url)
    creds = flow.credentials

    save_gmail_token(
        user["id"],
        {
            "token": creds.token,
            "refresh_token": creds.refresh_token,
            "token_uri": creds.token_uri,
            "client_id": creds.client_id,
            "client_secret": creds.client_secret,
            "scopes": creds.scopes,
        },
    )
    flash("Gmail connected. You can now scan real inbox emails.")
    return redirect(url_for("dashboard"))


@app.route("/gmail/disconnect", methods=["POST"])
def gmail_disconnect():
    user = current_user()
    if not user:
        return redirect(url_for("login"))
    get_db().execute("DELETE FROM gmail_tokens WHERE user_id = ?", (user["id"],))
    get_db().commit()
    flash("Gmail disconnected.")
    return redirect(url_for("dashboard"))


@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    user = current_user()
    if not user:
        return redirect(url_for("login"))

    result = None
    gmail_results = []
    action = "manual"
    if request.method == "POST":
        action = request.form.get("action", "manual")
        if action == "scan_gmail":
            if not gmail_connected_for_user(user["id"]):
                flash("Connect Gmail first to scan real inbox emails.")
                return redirect(url_for("dashboard"))
            try:
                gmail_results = fetch_and_classify_gmail(user["id"])
                if not gmail_results:
                    flash("No Gmail emails found to scan.")
            except Exception:
                flash("Could not fetch Gmail emails. Reconnect Gmail and try again.")
        else:
            sender = request.form.get("sender", "").strip()
            subject = request.form.get("subject", "").strip()
            body = request.form.get("body", "").strip()
            if not sender or not subject or not body:
                flash("Please fill all email fields.")
                return redirect(url_for("dashboard"))

            local_category, local_risk_score, local_reasons, local_ml_confidence, source = classify_email(sender, subject, body)
            external = external_ai_classify(sender, subject, body)
            if external:
                category = external.get("category", local_category)
                risk_score = int(external.get("risk_score", local_risk_score))
                ml_confidence = int(external.get("ml_confidence", local_ml_confidence))
                reasons = f"{external.get('reasons', local_reasons)} | Provider: {external.get('source', 'external')}"
                source = external.get("source", source)
            else:
                category = local_category
                risk_score = local_risk_score
                reasons = local_reasons
                ml_confidence = local_ml_confidence
            get_db().execute(
                """
                INSERT INTO emails (user_id, sender, subject, body, category, risk_score, reasons, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (user["id"], sender, subject, body, category, risk_score, reasons, datetime.utcnow().isoformat()),
            )
            get_db().commit()
            result = {
                "category": category,
                "risk_score": risk_score,
                "reasons": reasons,
                "ml_confidence": ml_confidence,
                "source": source,
            }

    history = get_db().execute(
        """
        SELECT sender, subject, category, risk_score, reasons, created_at
        FROM emails WHERE user_id = ? ORDER BY id DESC LIMIT 10
        """,
        (user["id"],),
    ).fetchall()

    proxy_email = build_proxy_email(user["username"])
    return render_template(
        "dashboard.html",
        user=user,
        result=result,
        gmail_results=gmail_results,
        gmail_connected=gmail_connected_for_user(user["id"]),
        action=action,
        history=history,
        proxy_email=proxy_email,
        demo_email_cases=DEMO_EMAIL_CASES,
    )


with app.app_context():
    init_db()


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, host="0.0.0.0", port=int(os.environ.get("PORT", "5000")))
