import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))

import streamlit as st
from agent import handle_ticket

st.title("FastAPI Support Agent")
st.caption("Powered by RAG + LLM with automatic escalation")

customer_tab, agent_tab = st.tabs(["Customer View", "Agent View"])

with customer_tab:
    question = st.text_area("Describe your issue", placeholder="I'm getting a 422 error when sending a POST request...")
    if st.button("Submit Ticket") and question:
        with st.spinner("Searching docs and past tickets..."):
            response = handle_ticket(question)
            st.session_state["response"] = response

        if st.session_state["response"].status == "resolved":
            st.success("Your issue has been resolved!")
            st.markdown(f"**Answer:** {st.session_state['response'].answer}")
            st.caption(f"Confidence: {st.session_state['response'].confidence}/10")
        else:
            st.warning("Your ticket has been escalated to a human agent.")
            st.markdown("We'll get back to you shortly with a detailed response.")

with agent_tab:
    st.subheader("Internal Agent Response")
    if "response" in st.session_state:
        st.json(st.session_state["response"].model_dump())
    else:
        st.info("Submit a ticket in the Customer View tab to see agent details here.")
