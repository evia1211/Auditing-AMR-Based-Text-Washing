from src.washer.direct.washer import DirectWasher


def main():
    washer = DirectWasher()

    examples = [
    	"The restaurant offers fresh seafood, outdoor seating, and live music every Friday evening.",
    	"Due to heavy rainfall, the outdoor concert was postponed until the following weekend.",
    	"Researchers discovered that regular physical activity can improve sleep quality and reduce stress.",
    ]

    for original in examples:
        rewritten = washer.rewrite(original)

        print("\nOriginal:", original)
        print("Rewritten:", rewritten)


if __name__ == "__main__":
    main()