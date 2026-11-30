"""AI supervisor layer: risk overrides, news, events, briefings and decision log.

The agent (Claude, run on a schedule) reads a briefing and may only REDUCE risk:
pause entries, cap position size, or flatten — always with a reason and an expiry.
Anything that adds risk (lifting a user's override, enabling live trading, raising
limits) stays with the user.
"""
