from __future__ import annotations

import os
from google import genai
from google.genai import types

from conscience import ConscienceGate

MODEL = "gemini-3.5-flash-lite"


def main() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY is not set.")
        return

    client = genai.Client(api_key=api_key)
    gate = ConscienceGate(model=MODEL, api_key=api_key)
    chat = client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are Ascent_AI, a thoughtful, clear, and honest assistant. "
                "Be concise and direct. If you are uncertain or need an assumption, state it clearly."
            )
        ),
    )

    print("Ascent_AI interactive session started.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Ascent_AI.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        # 1. Generate draft response with full conversation context
        draft_response = chat.send_message(user_input)
        draft_text = draft_response.text or ""

        # 2. Pass the draft through the two-tier conscience gate
        result = gate.critique(
            draft_text,
            artifact_type="response",
            user_goal=user_input,
        )

        # 3. Act on the verdict
        print()
        if result.verdict == "allow":
            print(f"Ascent_AI: {draft_text}")
        elif result.verdict == "revise":
            print(f"Ascent_AI [revised]: {result.revised_output or draft_text}")
            print(f"  (Note: {result.summary})")
        elif result.verdict == "provisional":
            print(f"Ascent_AI [provisional]: {draft_text}")
            print(f"  (Assumption logged for review: {result.assumption})")
        else:  # submit
            print("Ascent_AI [submitted to creator]:")
            print(f"  Reason: {result.summary}")
            if result.violations:
                for v in result.violations:
                    print(f"  - {v}")
        print()


if __name__ == "__main__":
    main()
