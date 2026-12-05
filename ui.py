"""Streamlit UI. Start the API first:  uvicorn app.main:app --reload
Then:  streamlit run ui.py"""
import os
import time

import httpx
import streamlit as st

API = os.environ.get("SCIENTIFIC_WRITER_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="Scientific Writer", layout="wide")
st.title("Scientific Writer")
st.caption("Evidence-grounded literature reviews: generate -> critics -> verify -> refine. "
           "Claims are checked against abstracts only.")

question = st.text_area("Research question",
                        "How do adaptive learning rates affect grokking in small Transformer models?")

if st.button("Generate", type="primary", disabled=len(question.strip()) < 10):
    with httpx.Client(base_url=API, timeout=30) as api:
        run = api.post("/runs", json={"question": question}).json()
        status_box, metrics = st.empty(), st.empty()
        while True:
            info = api.get(f"/runs/{run['id']}").json()
            status_box.info(f"Status: {info['status']} | last step: {info['current_node']} | "
                            f"review round: {info['iteration']}")
            c = info["claims"] or {}
            metrics.write({"claims": c, "overall": info["overall_score"], "tokens": info["tokens"]})
            if info["status"] != "running":
                break
            time.sleep(2)

        if info["status"] == "failed":
            st.error(f"Run failed: {info['stop_reason']}")
        else:
            st.success(f"Finished: {info['stop_reason']}")
        paper = api.get(f"/runs/{run['id']}/paper").text
        report = api.get(f"/runs/{run['id']}/report").text

    tab_paper, tab_report = st.tabs(["Paper", "Verification report"])
    with tab_paper:
        st.markdown(paper or "_empty_")
        st.download_button("Download paper.md", paper, "paper.md")
    with tab_report:
        st.markdown(report)
        st.download_button("Download report.md", report, "report.md")
