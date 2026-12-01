#this is how the browser looks

import streamlit as st
from Scout_step5 import create_chat_history, get_agent_response

company_logo = "images/the_keepsake.svg"
scount_icon = "images/scout_icon.svg"

st.set_page_config(page_title="Scout", page_icon= scount_icon)
st.title("Scout – Keepsake Business Analyst")
st.image(company_logo)
st.caption("Business Analyst")

# Streamlit reruns this script on every interaction,
# so the history must live in session_state to persist.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = create_chat_history()

# Sidebar: reset button
with st.sidebar:
    if st.button("Clear conversation"):
        st.session_state.chat_history = create_chat_history()
        st.rerun()

AVATARS = {
    "user": "😗",
    "assistant": "🐙",   # or "images/scout.png"
}

# Show previous messages (skip the system prompt)
for message in st.session_state.chat_history:
    if message["role"] == "system":
        continue
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        st.markdown(message["content"])

# Handle new input
user_prompt = st.chat_input("Ask Scout a question...")

if user_prompt:
    with st.chat_message("user", avatar="😗"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar="🐙"):
        with st.spinner("Scout is thinking..."):
            reply = get_agent_response(st.session_state.chat_history, user_prompt)
        st.markdown(reply)
