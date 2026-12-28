import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="TierRoute Dashboard",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ TierRoute: Cost-Optimized LLM Router")
st.caption(
    "Confidence-gated routing (threshold: 0.65) between Tier 0 (`llama3.2:3b`) "
    "and Tier 1 (`qwen2.5:7b `) with live telemetry and shadow cost tracking."
)

# Sidebar configuration
with st.sidebar:
    st.header("Connection")
    api_base = st.text_input(
        "FastAPI Base URL",
        value="http://127.0.0.1:8000",
    ).rstrip("/")
    st.markdown("---")
    st.markdown("**Quick Presets**")
    st.code(
        "Fix the spelling in: I am lerning pyhton.",
        language="text",
    )
    st.code(
        "Fix the spelling in: I am lerning pyhton; also design a SQL database schema for a hospital system.",
        language="text",
    )
    st.caption("Tip: Local Tier 1 (`deepseek-r1:8b`) calls can take 2–3 minutes.")


def fetch_stats(base_url: str):
    resp = requests.get(f"{base_url}/stats", timeout=10)
    resp.raise_for_status()
    return resp.json()


tab_router, tab_stats = st.tabs(["Live Router", "Telemetry & Savings"])

# ─────────────────────────────────────────
# TAB 1: LIVE ROUTER (/route & /route/multi)
# ─────────────────────────────────────────
with tab_router:
    mode = st.radio(
        "Routing Mode",
        options=["Single Prompt (/route)", "Multi-Part Decomposer (/route/multi)"],
        horizontal=True,
    )

    col_left, col_right = st.columns([2, 1])
    with col_left:
        prompt = st.text_area(
            "Enter your prompt",
            height=130,
            placeholder="Type a simple task, a complex task, or combine two with ';' / numbered lists...",
        )

    with col_right:
        override = None
        max_tasks = 5
        if mode.startswith("Single"):
            override_choice = st.selectbox(
                "Manual Tier Override (optional)",
                options=["Auto (ML Router)", "Force Tier 0 (llama3.2:3b)", "Force Tier 1 (qwen2.5:7b)"],
            )
            if override_choice.startswith("Force Tier 0"):
                override = 0
            elif override_choice.startswith("Force Tier 1"):
                override = 1
        else:
            max_tasks = st.slider("Max Sub-tasks", min_value=2, max_value=5, value=5)

    if st.button("Run TierRoute", type="primary", use_container_width=False):
        if not prompt.strip():
            st.warning("Please enter a prompt first.")
        else:
            with st.spinner("Routing and calling local Ollama model..."):
                try:
                    if mode.startswith("Single"):
                        payload = {"prompt": prompt, "override": override}
                        resp = requests.post(
                            f"{api_base}/route",
                            json=payload,
                            timeout=300,
                        )
                        resp.raise_for_status()
                        data = resp.json()

                        decision = data["decision"]
                        metrics = data["metrics"]

                        st.success(
                            f"Routed to **Tier {decision['tier']} (`{decision['model']}`)** — "
                            f"{decision['reason']}"
                        )

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Confidence", f"{decision['confidence']:.2f}")
                        m2.metric("Model Latency", f"{metrics['model_latency_ms'] / 1000:.2f} s")
                        m3.metric("Tokens (In / Out)", f"{metrics['input_tokens']} / {metrics['output_tokens']}")
                        m4.metric("Shadow Cost", f"${metrics['shadow_cost']:.6f}")

                        st.subheader("Model Reply")
                        if data["reply"].strip():
                            st.markdown(data["reply"])
                        else:
                            st.info(
                                "Reply was empty — `qwen2.5:7b` likely hit the `num_predict` "
                                "token limit inside its reasoning (`<think>`) block."
                            )

                    else:
                        payload = {"prompt": prompt, "max_tasks": max_tasks}
                        resp = requests.post(
                            f"{api_base}/route/multi",
                            json=payload,
                            timeout=600,
                        )
                        resp.raise_for_status()
                        data = resp.json()

                        totals = data["total_metrics"]
                        st.success(f"Decomposed into **{data['task_count']} sub-task(s)** and routed independently.")

                        t1, t2, t3, t4 = st.columns(4)
                        t1.metric("Sub-tasks", data["task_count"])
                        t2.metric("Total Model Latency", f"{totals['model_latency_ms'] / 1000:.2f} s")
                        t3.metric("Total Tokens (In / Out)", f"{totals['input_tokens']} / {totals['output_tokens']}")
                        t4.metric("Total Shadow Cost", f"${totals['shadow_cost']:.6f}")

                        st.subheader("Per-Task Breakdown")
                        for task in data["sub_tasks"]:
                            dec = task["decision"]
                            met = task["metrics"]
                            label = (
                                f"Task {task['task_index']}: Tier {dec['tier']} "
                                f"({dec['model']}) — conf {dec['confidence']:.2f} | "
                                f"{met['model_latency_ms'] / 1000:.1f}s | ${met['shadow_cost']:.6f}"
                            )
                            with st.expander(label, expanded=True):
                                st.markdown(f"**Sub-task:** {task['sub_task']}")
                                if task["reply"].strip():
                                    st.markdown(task["reply"])
                                else:
                                    st.info(
                                        "Empty reply — reasoning model hit token limit before emitting final text."
                                    )

                except requests.exceptions.ConnectionError:
                    st.error(
                        f"Could not connect to FastAPI at `{api_base}`. "
                        "Make sure `python -m uvicorn api.main:app --reload` is running."
                    )
                except requests.exceptions.Timeout:
                    st.error("Request timed out waiting for the local Ollama model.")
                except requests.exceptions.HTTPError as e:
                    st.error(f"API error: {e.response.status_code} — {e.response.text}")

# ─────────────────────────────────────────
# TAB 2: TELEMETRY & SAVINGS (/stats)
# ─────────────────────────────────────────
with tab_stats:
    col_head, col_refresh = st.columns([4, 1])
    with col_head:
        st.subheader("Tier Telemetry & Estimated Shadow Savings")
    with col_refresh:
        st.button("Refresh Stats")

    try:
        stats = fetch_stats(api_base)
        if not stats:
            st.info("No logged requests yet. Run a prompt in the **Live Router** tab first.")
        else:
            df = pd.DataFrame(stats)
            df["tier_label"] = df.apply(lambda r: f"Tier {r['tier']} ({r['model']})", axis=1)

            total_requests = int(df["requests"].sum())
            tier0_rows = df[df["tier"] == 0]
            tier1_rows = df[df["tier"] == 1]

            tier0_requests = int(tier0_rows["requests"].sum()) if not tier0_rows.empty else 0
            tier0_share = (tier0_requests / total_requests * 100) if total_requests else 0.0
            actual_cost = float(df["total_shadow_cost"].sum())

            # Estimate what all requests would have cost if every request went to Tier 1
            if not tier1_rows.empty and tier1_rows["requests"].sum() > 0:
                avg_tier1_cost = float(tier1_rows["total_shadow_cost"].sum() / tier1_rows["requests"].sum())
                baseline_cost = avg_tier1_cost * total_requests
                est_savings = max(baseline_cost - actual_cost, 0.0)
                savings_pct = (est_savings / baseline_cost * 100) if baseline_cost > 0 else 0.0
            else:
                baseline_cost = 0.0
                est_savings = 0.0
                savings_pct = 0.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Requests", total_requests)
            k2.metric("Tier 0 Offload Rate", f"{tier0_share:.1f}%")
            k3.metric("Actual Shadow Cost", f"${actual_cost:.6f}")
            k4.metric(
                "Est. Savings vs All-Tier-1",
                f"${est_savings:.6f}",
                delta=f"{savings_pct:.1f}% saved" if baseline_cost > 0 else None,
            )

            st.markdown("---")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Requests by Tier**")
                st.bar_chart(df.set_index("tier_label")["requests"])
            with c2:
                st.markdown("**Average Model Latency (ms)**")
                st.bar_chart(df.set_index("tier_label")["avg_latency_ms"])

            st.markdown("**Total Shadow Cost ($) by Tier**")
            st.bar_chart(df.set_index("tier_label")["total_shadow_cost"])

            st.markdown("**Raw `/stats` Snapshot**")
            st.dataframe(
                df[["tier", "model", "requests", "avg_latency_ms", "total_shadow_cost"]],
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Estimated savings assumes every Tier 0 request would otherwise incur the "
                "observed average Tier 1 shadow cost per request."
            )

    except requests.exceptions.ConnectionError:
        st.error(
            f"Could not reach `{api_base}/stats`. "
            "Start FastAPI first with `python -m uvicorn api.main:app --reload`."
        )