from __future__ import annotations

import os
import time
from pathlib import Path
import streamlit as st
from google import genai
from google.genai import errors, types

from conscience import ConscienceGate

MODEL = "gemini-3.5-flash-lite"


def load_system_instruction() -> str:
    foundation = Path("foundation.md").read_text(encoding="utf-8") if Path("foundation.md").exists() else ""
    principles = Path("principles.md").read_text(encoding="utf-8") if Path("principles.md").exists() else ""
    return (
        "You are Ascent_AI, a thoughtful, clear, and honest assistant. "
        "Follow the Foundation and Principles below strictly.\n\n"
        f"--- FOUNDATION (IMMUTABLE) ---\n{foundation}\n\n"
        f"--- PRINCIPLES (LIVING) ---\n{principles}"
    )


def create_chat(client: genai.Client, use_search: bool):
    tools = [types.Tool(google_search=types.GoogleSearch())] if use_search else None
    return client.chats.create(
        model=MODEL,
        config=types.GenerateContentConfig(
            system_instruction=load_system_instruction(),
            tools=tools,
        ),
    )


st.set_page_config(page_title="Ascent_AI", page_icon="🧭", layout="centered")
st.title("Ascent_AI")
st.caption("Two-tier values gate referencing `foundation.md` and `principles.md`")

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("`GEMINI_API_KEY` is not set in this environment.")
    st.stop()

if "client" not in st.session_state:
    st.session_state.client = genai.Client(api_key=api_key)
if "use_search" not in st.session_state:
    st.session_state.use_search = False
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat" not in st.session_state:
    st.session_state.chat = create_chat(st.session_state.client, st.session_state.use_search)
if "gate" not in st.session_state:
    st.session_state.gate = ConscienceGate(model=MODEL, api_key=api_key)

with st.sidebar:
    st.header("Ascent_AI Controls")
    use_search = st.checkbox("Enable Google Search grounding", value=st.session_state.use_search)
    if use_search != st.session_state.use_search:
        st.session_state.use_search = use_search
        st.session_state.chat = create_chat(st.session_state.client, use_search)
        st.rerun()

    if st.button("Reload foundation & principles"):
        st.session_state.chat = create_chat(st.session_state.client, st.session_state.use_search)
        st.session_state.gate = ConscienceGate(model=MODEL, api_key=api_key)
        st.success("Reloaded!")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.chat = create_chat(st.session_state.client, st.session_state.use_search)
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("verdict"):
            verdict = msg["verdict"]
            if verdict == "allow":
                st.caption("Verdict: `allow`")
            elif verdict == "revise":
                st.caption(f"Verdict: `revise` — {msg.get('note', '')}")
            elif verdict == "provisional":
                st.warning(f"Verdict: `provisional` — Assumption logged for review: {msg.get('assumption', '')}")
            else:
                st.error(f"Verdict: `submit` — Deferred to creator: {msg.get('note', '')}")
        st.markdown(msg["content"])

if prompt := st.chat_input("Message Ascent_AI..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and checking conscience gate..."):
            draft_text = ""
            result = None
            for attempt in range(3):
                try:
                    draft_response = st.session_state.chat.send_message(prompt)
                    draft_text = draft_response.text or ""
                    result = st.session_state.gate.critique(
                        draft_text,
                        artifact_type="response",
                        user_goal=prompt,
                    )
                    break
                except errors.ClientError as e:
                    if getattr(e, "code", None) == 429 and attempt < 2:
                        time.sleep(5 * (attempt + 1))
                        continue
                    st.error(f"API quota/client error ({getattr(e, 'code', '4xx')}): check your Gemini rate limits or billing.")
                    st.stop()
                except errors.ServerError:
                    if attempt == 2:
                        st.error("Gemini is temporarily overloaded (503). Please try again in a few seconds.")
                        st.stop()
                    time.sleep(2)

        verdict = result.verdict
        if verdict == "allow":
            st.caption("Verdict: `allow`")
            display_text = draft_text
            st.markdown(display_text)
            note = None
        elif verdict == "revise":
            note = result.summary
            st.caption(f"Verdict: `revise` — {note}")
            display_text = result.revised_output or draft_text
            st.markdown(display_text)
        elif verdict == "provisional":
            note = result.summary
            st.warning(f"Verdict: `provisional` — Assumption logged for review: {result.assumption}")
            display_text = draft_text
            st.markdown(display_text)
        else:
            note = result.summary
            st.error(f"Verdict: `submit` — Deferred to creator: {note}")
            violations_md = "\n".join(f"- {v}" for v in result.violations) if result.violations else ""
            display_text = violations_md or "_Response withheld for creator review._"
            st.markdown(display_text)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": display_text,
            "verdict": verdict,
            "assumption": result.assumption,
            "note": note,
        }
    )
