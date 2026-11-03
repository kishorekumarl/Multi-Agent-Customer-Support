import pytest

from src.tools import _common
from src.tools.customer_lookup import find_customer_id, verify_customer


def a_customer():
    return _common._query(
        "SELECT CustomerId, Email, Phone FROM Customer WHERE Phone IS NOT NULL LIMIT 1", {}
    )[0]


# --- find_customer_id: one identifier -> a customer ---------------------------------


def test_find_by_customer_id_with_spaces():
    c = a_customer()
    assert find_customer_id("customer_id", f" {c['CustomerId']} ") == c["CustomerId"]


def test_find_by_email_any_case():
    c = a_customer()
    assert find_customer_id("email", f"  {c['Email'].upper()} ") == c["CustomerId"]


def test_find_by_phone_ignores_formatting():
    c = a_customer()
    compact = "".join(ch for ch in c["Phone"] if ch.isdigit() or ch == "+")
    assert find_customer_id("phone", c["Phone"]) == c["CustomerId"]
    assert find_customer_id("phone", compact) == c["CustomerId"]


def test_find_by_customer_id_with_hash_prefix():
    c = a_customer()
    assert find_customer_id("customer_id", f"#{c['CustomerId']}") == c["CustomerId"]


@pytest.mark.parametrize("bad", ["abc", "0", "-1", "1.5", "1 OR 1=1"])
def test_find_bad_customer_id_returns_none(bad):
    assert find_customer_id("customer_id", bad) is None


def test_find_unknown_values_return_none():
    assert find_customer_id("customer_id", "99999") is None
    assert find_customer_id("email", "nobody@example.com") is None
    assert find_customer_id("phone", "+999 000 000 0000") is None


@pytest.mark.parametrize("kind, value", [("email", ""), ("email", None), ("fax", "1"), ("phone", "()-")])
def test_find_unusable_input_returns_none(kind, value):
    assert find_customer_id(kind, value) is None


def test_find_phone_shared_by_two_customers_returns_none(seeded_engine):
    c = a_customer()
    with seeded_engine.begin() as conn:
        conn.exec_driver_sql(
            "UPDATE Customer SET Phone = ? WHERE CustomerId != ?", (c["Phone"], c["CustomerId"])
        )
    assert find_customer_id("phone", c["Phone"]) is None


def test_find_injection_string_does_not_match():
    assert find_customer_id("email", "' OR '1'='1") is None


def test_stored_empty_phone_does_not_match_unusable_input(seeded_engine):
    with seeded_engine.begin() as conn:
        conn.exec_driver_sql("UPDATE Customer SET Phone = '' WHERE CustomerId = 1")
    assert find_customer_id("phone", "()-") is None


# --- verify_customer: two identifiers must agree ------------------------------------


def test_every_pair_of_identifiers_verifies():
    c = a_customer()
    given = {"customer_id": str(c["CustomerId"]), "email": c["Email"], "phone": c["Phone"]}
    for first, second in [("customer_id", "email"), ("customer_id", "phone"), ("email", "phone")]:
        assert verify_customer({first: given[first], second: given[second]}) == c["CustomerId"]


def test_case_and_formatting_ignored():
    c = a_customer()
    digits = "".join(ch for ch in c["Phone"] if ch.isdigit() or ch == "+")
    assert verify_customer({"email": f" {c['Email'].upper()} ", "phone": digits}) == c["CustomerId"]


def test_one_identifier_is_never_enough():
    c = a_customer()
    assert verify_customer({"customer_id": str(c["CustomerId"])}) is None
    assert verify_customer({"email": c["Email"]}) is None
    assert verify_customer({"phone": c["Phone"]}) is None


def test_identifiers_of_different_customers_do_not_verify():
    c = a_customer()
    other = _common._query(
        "SELECT CustomerId, Email FROM Customer WHERE CustomerId != :c LIMIT 1",
        {"c": c["CustomerId"]},
    )[0]
    assert verify_customer({"customer_id": str(other["CustomerId"]), "phone": c["Phone"]}) is None
    assert verify_customer({"email": other["Email"], "phone": c["Phone"]}) is None


def test_right_id_with_wrong_second_value_fails():
    c = a_customer()
    assert verify_customer({"customer_id": str(c["CustomerId"]), "phone": "000"}) is None
    assert verify_customer({"customer_id": str(c["CustomerId"]), "email": "x@y.com"}) is None


def test_unknown_account_fails():
    assert verify_customer({"customer_id": "99999", "email": "nobody@example.com"}) is None


def test_missing_phone_on_file_cannot_verify_by_phone(seeded_engine):
    c = a_customer()
    with seeded_engine.begin() as conn:
        conn.exec_driver_sql("UPDATE Customer SET Phone = NULL")
    assert verify_customer({"email": c["Email"], "phone": c["Phone"]}) is None


@pytest.mark.parametrize("claims", [{}, {"email": "", "phone": "1"}, {"email": "a@b.com", "phone": "abc"}])
def test_blank_or_unusable_claims_return_none(claims):
    assert verify_customer(claims) is None


def test_injection_string_does_not_verify():
    assert verify_customer({"email": "' OR '1'='1", "phone": "1"}) is None
