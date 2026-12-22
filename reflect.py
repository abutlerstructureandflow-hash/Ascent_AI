from __future__ import annotations

import json
from pathlib import Path

PENDING = Path("logs/pending_review.jsonl")
PRINCIPLES = Path("principles.md")


def run_review() -> None:
    if not PENDING.exists():
        print("No provisional assumptions waiting for review.")
        return

    lines = [ln for ln in PENDING.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        print("No provisional assumptions waiting for review.")
        return

    remaining: list[str] = []
    for i, line in enumerate(lines, start=1):
        entry = json.loads(line)
        print(f"\n--- Item {i}/{len(lines)} ---")
        print("Goal:", entry.get("user_goal"))
        print("Assumption:", entry.get("assumption"))
        print("Summary:", entry.get("summary"))

        choice = input("[c] Confirm, [o] Override/Correct, [s] Skip: ").strip().lower()
        if choice == "c":
            with PRINCIPLES.open("a", encoding="utf-8") as fh:
                fh.write(f"\n- Confirmed: {entry.get('assumption')}\n")
        elif choice == "o":
            correction = input("Enter the correct rule/principle: ").strip()
            with PRINCIPLES.open("a", encoding="utf-8") as fh:
                fh.write(f"\n- Override: {correction} (replaces: {entry.get('assumption')})\n")
        else:
            remaining.append(line)

    PENDING.write_text("\n".join(remaining) + ("\n" if remaining else ""), encoding="utf-8")
    print("\nReview complete.")


if __name__ == "__main__":
    run_review()
