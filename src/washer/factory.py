from .direct.washer import DirectWasher
from .facts_only.washer import FactsOnlyWasher


def create_washer(name: str, config=None):
    name = name.strip().lower()

    if name == "direct":
        return DirectWasher(config)

    if name == "facts_only":
        return FactsOnlyWasher(config)

    raise ValueError(
        f"Unknown washer: {name}. "
        "Available washers: direct, facts_only"
    )