import pandas as pd

audit_path = "experiments/results/direct_audit.csv"

df = pd.read_csv(audit_path)

total = len(df)

preservation_rate = df["facts_preserved"].mean() * 100
rewrite_rate = df["meaningful_rewrite"].mean() * 100
addition_rate = df["added_information"].mean() * 100

print("\nDirect Washer Evaluation")
print(f"Total examples:       {total}")
print(f"Fact preservation:    {preservation_rate:.1f}%")
print(f"Meaningful rewriting: {rewrite_rate:.1f}%")
print(f"Added information:    {addition_rate:.1f}%")

print("\nFailed Examples")

for _, row in df.iterrows():
    if row["facts_preserved"] == 0 or row["meaningful_rewrite"] == 0:
        print(f"{row['id']}: {row['notes']}")