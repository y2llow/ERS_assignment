"""Shared skill and shift predicates. Missing roster means legacy always-on duty."""
def skills(value):
    return {s.strip() for s in (value.split(";") if isinstance(value, str) else value) if s.strip()}


def on_duty(responder, now):
    return "shifts" not in responder or any(a <= now < b for a, b in responder["shifts"])


def covers_shift(responder, start, end):
    return "shifts" not in responder or any(a <= start < b and end <= b for a, b in responder["shifts"])
