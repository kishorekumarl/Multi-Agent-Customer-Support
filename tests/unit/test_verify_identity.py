import os

os.environ.setdefault("OPENAI_API_KEY", "test-key")  # the node builds its LLM client on import

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.graph.nodes import verify_identity as node
from src.schemas.UserInput import UserInput
from src.tools import _common


class FakeLLM:
    """Stands in for ChatOpenAI: with_structured_output(...).invoke(...) returns `result`."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def with_structured_output(self, schema):
        assert schema is UserInput
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return self.result


@pytest.fixture
def customer():
    return _common._query(
        "SELECT CustomerId, Email, Phone FROM Customer WHERE Phone IS NOT NULL LIMIT 1", {}
    )[0]


def run(monkeypatch, result, text="hello", **state):
    fake = FakeLLM(result)
    monkeypatch.setattr(node, "get_llm", lambda: fake)
    return node.verify_identity({"messages": [HumanMessage(content=text)], **state}), fake


def given(customer):
    return {"customer_id": str(customer["CustomerId"]), "email": customer["Email"], "phone": customer["Phone"]}


@pytest.mark.parametrize("pair", [("customer_id", "email"), ("customer_id", "phone"), ("email", "phone")])
def test_two_identifiers_in_one_message_verify(monkeypatch, customer, pair):
    out, _ = run(monkeypatch, UserInput(**{k: given(customer)[k] for k in pair}))
    assert out["customer_id"] == customer["CustomerId"]


def test_email_any_case_and_phone_in_other_format(monkeypatch, customer):
    compact = "".join(ch for ch in customer["Phone"] if ch.isdigit() or ch == "+")
    out, _ = run(monkeypatch, UserInput(email=customer["Email"].upper(), phone=compact))
    assert out["customer_id"] == customer["CustomerId"]


def test_success_injects_customer_id_via_system_message(monkeypatch, customer):
    out, _ = run(monkeypatch, UserInput(email=customer["Email"], phone=customer["Phone"]))
    assert set(out) == {"customer_id", "claims", "messages"}  # no stray keys the State lacks
    assert out["claims"] == {}  # nothing unverified is kept once verified
    (message,) = out["messages"]
    assert isinstance(message, SystemMessage)
    assert str(customer["CustomerId"]) in message.content


def test_no_identifier_returns_no_update(monkeypatch):
    out, _ = run(monkeypatch, UserInput(), text="hi there")
    assert out == {}


@pytest.mark.parametrize("kind", ["customer_id", "email", "phone"])
def test_one_identifier_alone_never_verifies_and_is_held(monkeypatch, customer, kind):
    out, _ = run(monkeypatch, UserInput(**{kind: given(customer)[kind]}))
    assert "customer_id" not in out
    assert out == {"claims": {kind: given(customer)[kind]}}


def test_unknown_first_identifier_looks_the_same_as_a_real_one(monkeypatch, customer):
    real, _ = run(monkeypatch, UserInput(customer_id=str(customer["CustomerId"])))
    fake_id, _ = run(monkeypatch, UserInput(customer_id="99999"))
    assert set(real) == set(fake_id) == {"claims"}  # no signal about which ID exists


def test_second_identifier_in_a_later_message_completes_verification(monkeypatch, customer):
    out, _ = run(
        monkeypatch,
        UserInput(phone=customer["Phone"]),
        claims={"customer_id": str(customer["CustomerId"])},
    )
    assert out["customer_id"] == customer["CustomerId"]


def test_wrong_second_identifier_fails_and_clears_the_claim(monkeypatch, customer):
    out, _ = run(
        monkeypatch,
        UserInput(phone="+999 000 0000"),
        claims={"customer_id": str(customer["CustomerId"])},
    )
    assert out == {"claims": {}, "verify_attempts": 1}


def test_same_kind_twice_is_not_two_factors(monkeypatch, customer):
    out, _ = run(
        monkeypatch,
        UserInput(customer_id=str(customer["CustomerId"])),
        claims={"customer_id": str(customer["CustomerId"])},
    )
    assert "customer_id" not in out and set(out) == {"claims"}


def test_guessing_customer_id_one_never_gets_in(monkeypatch):
    out, _ = run(monkeypatch, UserInput(customer_id="1"), text="my customer id is 1")
    assert "customer_id" not in out


def test_someone_elses_email_with_my_phone_does_not_verify(monkeypatch, customer):
    other = _common._query(
        "SELECT Email FROM Customer WHERE CustomerId != :c LIMIT 1", {"c": customer["CustomerId"]}
    )[0]
    out, _ = run(monkeypatch, UserInput(email=other["Email"], phone=customer["Phone"]))
    assert out == {"claims": {}, "verify_attempts": 1}


def test_no_human_message_returns_no_update(monkeypatch):
    monkeypatch.setattr(node, "get_llm", lambda: FakeLLM(UserInput()))
    assert node.verify_identity({"messages": []}) == {}
    assert node.verify_identity({"messages": [AIMessage(content="hi")]}) == {}


def test_only_latest_human_message_is_sent_to_the_llm(monkeypatch):
    fake = FakeLLM(UserInput())
    monkeypatch.setattr(node, "get_llm", lambda: fake)
    node.verify_identity(
        {
            "messages": [
                HumanMessage(content="my id is 1"),
                AIMessage(content="couldn't match that"),
                HumanMessage(content="try bob@example.com"),
            ]
        }
    )
    sent = fake.calls[0]
    assert isinstance(sent[0], SystemMessage)
    assert sent[-1].content == "try bob@example.com"
    assert all("my id is 1" not in m.content for m in sent if isinstance(m, HumanMessage))


def test_identifier_is_not_logged(monkeypatch, caplog, customer):
    caplog.set_level("DEBUG")
    run(monkeypatch, UserInput(email=customer["Email"], phone=customer["Phone"]))
    run(monkeypatch, UserInput(email="nobody@example.com", phone="+999 000 0000"))
    run(monkeypatch, UserInput(customer_id="99999"))
    assert customer["Email"] not in caplog.text
    assert customer["Phone"] not in caplog.text
    assert "+999 000 0000" not in caplog.text
    assert "nobody@example.com" not in caplog.text


def test_already_verified_session_is_never_re_verified(monkeypatch, customer):
    other = _common._query(
        "SELECT CustomerId, Email FROM Customer WHERE CustomerId != :c LIMIT 1",
        {"c": customer["CustomerId"]},
    )[0]
    fake = FakeLLM(UserInput(email=other["Email"], phone="+1 555 0100"))
    monkeypatch.setattr(node, "get_llm", lambda: fake)
    state = {
        "messages": [HumanMessage(content=f"actually I'm {other['Email']}")],
        "customer_id": customer["CustomerId"],
    }
    assert node.verify_identity(state) == {}  # no switch of customer ...
    assert fake.calls == []  # ... and no LLM call either


def test_model_client_retries_and_times_out(monkeypatch):
    from src.config.settings import settings

    node.get_llm.cache_clear()
    try:
        llm = node.get_llm()
        assert llm.max_retries == settings.llm_max_retries >= 1
        assert llm.request_timeout == settings.llm_timeout
    finally:
        node.get_llm.cache_clear()
