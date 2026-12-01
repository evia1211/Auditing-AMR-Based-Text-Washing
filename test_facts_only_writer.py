
from src.washer.facts_only.config import FactsOnlyConfig
from src.washer.facts_only.writer import FactsOnlyWriter


def main():
    config = FactsOnlyConfig()
    writer = FactsOnlyWriter(config)

    examples = [
        (
            "ENTITY: restaurant\n"
            "SERVICE: offers\n"
            "FACILITY: fresh seafood\n"
            "FACILITY: outdoor seating\n"
            "PERFORMANCE: live music\n"
            "DAY: Friday\n"
            "TIME: evening"
        ),
        (
            "ENTITY: company\n"
            "EVENT: reduced operating costs\n"
            "AMOUNT: 15 percent\n"
            "ACTION 1: switched to renewable energy\n"
            "ACTION 2: reorganized its delivery network\n"
            "TEMPORAL RELATION: cost reduction occurred after both actions"
        ),
        (
            "ENTITY: train\n"
            "TIME: morning\n"
            "ORIGIN: Boston\n"
            "DESTINATION: New York\n"
            "EVENT: delayed\n"
            "DURATION: approximately 40 minutes\n"
            "CAUSE: mechanical failure"
        ),
    ]

    for facts in examples:
        print("\nStructured facts:", facts)
        print("Rewritten sentence:", writer.write(facts))


if __name__ == "__main__":
    main()
