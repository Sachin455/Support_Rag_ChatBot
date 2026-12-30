import pytest
from fastapi.testclient import TestClient

from app import bot as bot_module, llm
from app.config import ROOT, Settings
from app.documents import extract_chunks
from app.main import create_app


@pytest.fixture
def settings(tmp_path):
    return Settings(embedder="hash", llm_provider="none", data_dir=str(tmp_path), admin_key="",
                    min_coverage=0.5, min_cosine=0.7)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def upload(client, name, data=None, company="demo", **kw):
    data = data if data is not None else (ROOT / "sample_docs" / name).read_bytes()
    return client.post("/api/documents", data={"company": company}, files={"file": (name, data)}, **kw)


def ask(client, message, company="demo", conversation="c1"):
    r = client.post("/api/chat", json={"company": company, "conversation": conversation, "message": message})
    assert r.status_code == 200
    return r.json()


@pytest.mark.parametrize("name,question,expected", [
    ("returns-policy.pdf", "How many days to return an item?", "30 days"),
    ("shipping-guide.docx", "What is the shipping fee for the Kathmandu Valley?", "Rs 100"),
    ("faq.txt", "What does error HG-204 mean?", "battery"),
])
def test_answers_with_source_from_each_file_type(client, name, question, expected):
    assert upload(client, name).status_code == 200
    r = ask(client, question)
    assert expected in r["answer"] and r["sources"][0]["file"] == name


def test_html_skips_scripts():
    chunks = extract_chunks("a.html", b"<h1>Hours</h1><script>bad()</script><p>Open at 9</p>")
    assert chunks[0].location == "Hours" and chunks[0].text == "Open at 9"


def test_long_text_overlaps_and_loses_nothing():
    words = [f"w{i}" for i in range(500)]
    chunks = extract_chunks("a.txt", " ".join(words).encode())
    assert {w for c in chunks for w in c.text.split()} == set(words)
    assert chunks[0].text.split()[-30:] == chunks[1].text.split()[:30]


def test_companies_never_see_each_other(client):
    upload(client, "faq.txt", company="one")
    assert ask(client, "Do you accept Khalti?", company="two")["escalated"]
    assert client.get("/api/tickets?company=one").json() == []


def test_unknown_question_creates_ticket(client):
    upload(client, "faq.txt")
    r = ask(client, "Do you offer student discounts?")
    assert r["escalated"] and client.get("/api/tickets?company=demo").json()[0]["id"] == r["ticket"]


def test_asking_for_a_person(client):
    upload(client, "faq.txt")
    assert ask(client, "Can I speak to a real person?")["reason"] == "customer asked for a person"


def test_follow_up_uses_history(client):
    upload(client, "faq.txt")
    ask(client, "What is the warranty on tents?")
    assert "accidental" in ask(client, "Does it cover accidental damage?")["answer"]


def test_reupload_replaces_old_version(client):
    upload(client, "a.txt", b"Delivery fee is 100 rupees.")
    upload(client, "a.txt", b"Delivery fee is 200 rupees.")
    assert "200" in ask(client, "What is the delivery fee?")["answer"]
    assert client.get("/api/documents?company=demo").json() == [{"source": "a.txt", "chunks": 1}]


def test_bad_uploads(client):
    assert upload(client, "a.exe", b"x").status_code == 400
    assert upload(client, "a.pdf", b"not a pdf").status_code == 400
    assert upload(client, "a.txt", b"").status_code == 400
    assert upload(client, "a.txt", b"x" * (10 * 1024 * 1024 + 1)).status_code == 413


def test_admin_key(settings):
    settings.admin_key = "secret"
    with TestClient(create_app(settings)) as c:
        assert upload(c, "faq.txt").status_code == 401
        assert c.get("/api/tickets?company=demo").status_code == 401
        assert upload(c, "faq.txt", headers={"X-Admin-Key": "secret"}).status_code == 200


@pytest.mark.parametrize("reply,escalated", [
    ("We take Khalti [1].", False), ("NOT_FOUND", True), ("We take Khalti.", True), ("We take PayPal [9].", True)])
def test_llm_answers_need_a_valid_source(client, monkeypatch, reply, escalated):
    upload(client, "faq.txt")
    monkeypatch.setattr(bot_module, "complete", lambda *a: reply)
    assert ask(client, "Do you accept Khalti?")["escalated"] is escalated


def test_llm_outage_hands_off(client, monkeypatch):
    def fail(*a):
        raise RuntimeError("down")
    upload(client, "faq.txt")
    monkeypatch.setattr(bot_module, "complete", fail)
    assert ask(client, "Do you accept Khalti?")["reason"] == "AI service error"


@pytest.mark.parametrize("provider,body", [
    ("anthropic", {"content": [{"type": "text", "text": "Yes [1]"}]}),
    ("openai", {"choices": [{"message": {"content": "Yes [1]"}}]})])
def test_llm_request_format(settings, monkeypatch, provider, body):
    sent = {}

    class Reply:
        def raise_for_status(self): pass
        def json(self): return body

    monkeypatch.setattr(llm.httpx, "post", lambda url, **kw: sent.update(kw["json"]) or Reply())
    settings.llm_provider, settings.llm_model = provider, "some-model"
    hit = type("Hit", (), {"source": "faq.txt", "location": "Payment", "text": "We accept Khalti."})
    assert llm.complete(settings, [], "Khalti?", [hit]) == "Yes [1]"
    assert "We accept Khalti." in sent["messages"][-1]["content"]
