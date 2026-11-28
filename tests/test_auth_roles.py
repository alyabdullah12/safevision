"""Basic auth / role unit checks (no Flask server required for resolve_role)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.extensions import resolve_role, send_telegram_message, send_telegram_alert, fp_learner


def test_resolve_role_none():
    assert resolve_role("", "secret") is None
    assert resolve_role("wrong", "secret") is None


def test_resolve_role_operator():
    assert resolve_role("op-pass", operator_password="op-pass") == "operator"


def test_resolve_role_manager(monkeypatch=None):
    os.environ["AIVISION_MANAGER_PASSWORD"] = "mgr-pass"
    try:
        assert resolve_role("mgr-pass", operator_password="op-pass") == "manager"
        assert resolve_role("op-pass", operator_password="op-pass") == "operator"
    finally:
        os.environ.pop("AIVISION_MANAGER_PASSWORD", None)


def test_fp_learner():
    fp_learner.reset()
    fp_learner.record("false_positive")
    assert fp_learner.effective_threshold(0.5) >= 0.5
    st = fp_learner.stats()
    assert st["false_positives"] >= 1
    fp_learner.reset()


if __name__ == "__main__":
    test_resolve_role_none()
    test_resolve_role_operator()
    test_resolve_role_manager()
    test_fp_learner()
    print("test_auth_roles OK")
