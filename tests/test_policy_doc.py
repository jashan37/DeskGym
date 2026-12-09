"""POLICY.md becomes the agent's system prompt, so it must agree with the code."""

import re

from deskgym import config
from deskgym.env.policy import RULES
from deskgym.env.tools import TOOLS

POLICY = (config.REPO_ROOT / "POLICY.md").read_text()

# Backticked names in the handbook that are fields or enum values, not tools.
NON_TOOL_NAMES = {"refundable_inr", "days_since_delivery", "promised_by", "delivery_delay"}


def test_handbook_states_every_rule() -> None:
    for rule in RULES:
        assert f"**{rule} — " in POLICY, rule


def test_handbook_numbers_match_config() -> None:
    assert f"₹{config.REFUND_APPROVAL_LIMIT_INR:,.0f}" in POLICY  # ₹5,000
    assert f"{config.REFUND_WINDOW_DAYS} days" in POLICY
    for max_pct, max_cap in config.COUPON_CAPS.values():
        assert f"{max_pct}%" in POLICY
        assert f"₹{max_cap:,.0f}" in POLICY


def test_handbook_only_names_real_tools() -> None:
    names = set(re.findall(r"`([a-z]+_[a-z_]+)`", POLICY))
    assert names - NON_TOOL_NAMES <= set(TOOLS)


def test_handbook_fits_on_one_page() -> None:
    assert len(POLICY.split()) < 600
