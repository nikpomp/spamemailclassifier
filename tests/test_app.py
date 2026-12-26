import math

import pytest

import app as spam_app
from classifier import SpamModel


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(spam_app, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(spam_app, "USE_EXTERNAL_AI", False)
    with spam_app.app.app_context():
        spam_app.init_db()
    return spam_app.app.test_client()


@pytest.fixture
def signed_in(client):
    form = {"username": "asha", "password": "Str0ng-pass"}
    client.post("/register", data=form)
    client.post("/login", data=form)
    return client


def test_model_matches_a_hand_calculation():
    model = SpamModel({"threshold": 0.5, "intercept": -1.0, "words": {"free": [1.0, 3.0], "meeting": [1.0, -3.0]}})
    probability, words = model.predict("FREE unknown")
    assert probability == pytest.approx(1 / (1 + math.exp(-2)))
    assert words == ["free"]
    assert model.predict("")[0] == pytest.approx(1 / (1 + math.e))


@pytest.mark.parametrize("subject, body, expected", [
    ("Urgent: Verify your account now", "Your account is suspended. Click here to reset your password!! http://a.test", "Fraud"),
    ("Project meeting notes for Monday", "Please review the meeting agenda and share updates before tomorrow.", "Legitimate"),
    ("Make money fast", "Click here to order now. Free money, guaranteed! To be removed from our mailing list reply remove.", "Spam"),
])
def test_example_emails(subject, body, expected):
    category = spam_app.classify_email("someone@example.org", subject, body)[0]
    assert category == expected or (expected == "Spam" and category == "Fraud")


def test_dashboard_needs_login(client):
    assert client.get("/dashboard").status_code == 302


def test_classify_and_see_history(signed_in):
    page = signed_in.post("/dashboard", data={"sender": "a@example.org", "subject": "<b>Hello</b>", "body": "Lunch tomorrow?"}).text
    assert "Spam Probability" in page and "Legitimate" in page
    assert "<b>Hello</b>" not in page


def test_history_is_private(signed_in):
    signed_in.post("/dashboard", data={"sender": "a@example.org", "subject": "Secret plan", "body": "Hello"})
    signed_in.get("/logout")
    other = {"username": "ravi", "password": "Str0ng-pass"}
    signed_in.post("/register", data=other)
    signed_in.post("/login", data=other)
    assert "Secret plan" not in signed_in.get("/dashboard").text


def test_wrong_password(client):
    client.post("/register", data={"username": "asha", "password": "Str0ng-pass"})
    assert "Invalid username or password" in client.post("/login", data={"username": "asha", "password": "x"}, follow_redirects=True).text
