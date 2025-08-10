from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import httpx
import plotly.express as px
import streamlit as st


ApiJson = Dict[str, Any]
PlanStage = Union[str, List[str]]
Plan = List[PlanStage]


@dataclass
class UiConfig:
    api_base_url: str = "http://127.0.0.1:8000"
    router_mode: str = "rules"  # or llm
    collect_trace: bool = False
    advanced_plan: bool = False


def _init_state() -> None:
    if "cfg" not in st.session_state:
        st.session_state["cfg"] = UiConfig()
    if "agents_cache" not in st.session_state:
        st.session_state["agents_cache"] = []
    if "history" not in st.session_state:
        st.session_state["history"] = []  # type: List[Tuple[str, ApiJson]]


def set_page() -> None:
    st.set_page_config(page_title="A2A Front Desk", layout="wide")


def sidebar(cfg: UiConfig) -> None:
    st.sidebar.title("A2A Front Desk")

    # Reset
    if st.sidebar.button("Reset page state"):
        for k in ["cfg", "agents_cache", "history"]:
            if k in st.session_state:
                del st.session_state[k]
        _init_state()
        st.experimental_rerun()

    # API base
    cfg.api_base_url = st.sidebar.text_input(
        "API Base URL",
        value=cfg.api_base_url,
        help="Where the FastAPI service is running.",
    )

    # Router mode header toggle
    cfg.router_mode = st.sidebar.radio("Router Mode", options=["rules", "llm"], index=0)

    # Trace collection
    cfg.collect_trace = st.sidebar.toggle("Collect trace", value=False)

    # Advanced plan mode
    cfg.advanced_plan = st.sidebar.toggle("Advanced plan mode", value=False)

    # Refresh agents
    if st.sidebar.button("Refresh agents"):
        st.session_state["agents_cache"] = fetch_agents(cfg)


@st.cache_data(ttl=60)
def cached_fetch_agents(api_base_url: str) -> List[ApiJson]:
    return _fetch_agents(api_base_url)


def fetch_agents(cfg: UiConfig) -> List[ApiJson]:
    try:
        return cached_fetch_agents(cfg.api_base_url)
    except Exception as exc:
        st.sidebar.error(f"Failed to fetch /agents: {exc}")
        return []


def _fetch_agents(api_base_url: str) -> List[ApiJson]:
    with httpx.Client(base_url=api_base_url, timeout=20.0) as client:
        resp = client.get("/agents")
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            raise ValueError("/agents response is not a list")
        return data


def render_agents_explorer(cards: List[ApiJson]) -> None:
    st.subheader("Agents Explorer")
    if not cards:
        st.info("No agents found.")
        return
    cols = st.columns(3)
    for idx, card in enumerate(cards):
        c = cols[idx % 3]
        with c:
            st.markdown(f"**{card.get('name','')}** v{card.get('version','')}  ")
            st.caption(card.get("description", ""))
            tags = card.get("capability_tags") or []
            if tags:
                st.write(" ".join([f"`{t}`" for t in tags]))
            st.write("Inputs:")
            for i in card.get("inputs", []):
                st.write(f"- {i}")
            st.write("Outputs:")
            for o in card.get("outputs", []):
                st.write(f"- {o}")
            ex = card.get("examples", [])
            if ex:
                st.write("Examples:")
                for e in ex:
                    st.code(e)
                    st.button(
                        "Copy",
                        key=f"copy_{card.get('name','')}_{idx}_{e}",
                        on_click=lambda text=e: st.session_state.update({"prompt_input": text}),
                    )


def build_plan_ui(cards: List[ApiJson]) -> Plan:
    st.markdown("#### Plan Builder")
    agents = [c.get("name", "") for c in cards]
    plan: Plan = []
    stage_count = st.number_input("Stages", min_value=1, max_value=10, value=1, step=1)
    for i in range(stage_count):
        st.write("")
        st.markdown(f"Stage {i+1}")
        mult = st.multiselect(
            "Agents (select one for sequential, multiple for parallel)",
            options=agents,
            key=f"stage_{i}_agents",
        )
        if not mult:
            st.warning("Select at least one agent for this stage.")
        elif len(mult) == 1:
            plan.append(mult[0])
        else:
            plan.append(mult)
    return plan


def build_request_body(cfg: UiConfig, text: str, plan: Optional[Plan]) -> ApiJson:
    body: ApiJson = {"text": text, "user_id": "ui"}
    if cfg.collect_trace:
        body["trace"] = True
    if plan:
        body["plan"] = plan
    return body


def send_request(cfg: UiConfig, body: ApiJson) -> Tuple[Optional[ApiJson], Optional[str]]:
    headers = {}
    if cfg.router_mode:
        headers["X-Router-Mode"] = cfg.router_mode
    try:
        with httpx.Client(base_url=cfg.api_base_url, timeout=20.0) as client:
            resp = client.post("/ask", json=body, headers=headers)
            resp.raise_for_status()
            return resp.json(), None
    except httpx.HTTPStatusError as he:
        return None, f"HTTP error: {he.response.status_code} {he.response.text}"
    except Exception as exc:  # noqa: BLE001
        return None, f"Request failed: {exc}"


def render_response(resp: ApiJson | None, err: str | None) -> None:
    st.subheader("Response & Trace")
    if err:
        st.error(err)
        return
    if not resp:
        st.info("No response yet.")
        return
    st.success("Success")
    st.code(json.dumps(resp, indent=2, ensure_ascii=False))

    # ExplainMath rendering
    result = resp.get("result", {}) if isinstance(resp, dict) else {}
    agent_name = result.get("agent")
    if agent_name == "explain_math" or "steps" in result:
        st.markdown("### Math Steps")
        steps = result.get("steps", [])
        for i, step in enumerate(steps, start=1):
            st.write(f"{i}. {step}")
        if "result" in result:
            st.info(f"Final result: {result['result']}")

    # Trace timeline (if provided)
    trace = resp.get("trace", []) if isinstance(resp, dict) else []
    if trace:
        st.markdown("### Timeline")
        # Normalize to DataFrame-like list of dicts
        rows = []
        for idx, item in enumerate(trace):
            # Expected fields: event/step, agent, duration_ms, started_at/finished_at optional
            agent = item.get("agent", item.get("step", f"step-{idx}"))
            start_ts = item.get("started_at", time.time())
            end_ts = item.get("finished_at", start_ts + max(0.0, float(item.get("duration_ms", 0)) / 1000.0))
            rows.append({
                "agent": agent,
                "start": start_ts,
                "end": end_ts,
                "duration_ms": item.get("duration_ms", None),
            })
        if rows:
            fig = px.timeline(rows, x_start="start", x_end="end", y="agent")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)

        # Compact table
        st.markdown("### Steps Table")
        st.dataframe(rows, use_container_width=True)

        # Downloads
        st.download_button("Download Trace JSON", data=json.dumps(trace, indent=2), file_name="trace.json")
        # Simple CSV
        import io

        buf = io.StringIO()
        buf.write("agent,start,end,duration_ms\n")
        for r in rows:
            buf.write(f"{r['agent']},{r['start']},{r['end']},{r['duration_ms']}\n")
        st.download_button("Download Trace CSV", data=buf.getvalue(), file_name="trace.csv")


def main() -> None:
    set_page()
    _init_state()
    cfg: UiConfig = st.session_state["cfg"]
    sidebar(cfg)

    tabs = st.tabs(["Ask & Plan", "Agents Explorer", "Response & Trace"])

    # Fetch agents once on load if empty
    if not st.session_state["agents_cache"]:
        st.session_state["agents_cache"] = fetch_agents(cfg)

    with tabs[1]:
        render_agents_explorer(st.session_state["agents_cache"])

    with tabs[0]:
        st.subheader("Ask & Plan")
        default_prompt = st.session_state.get("prompt_input", "what is A2A?")
        text = st.text_area("Prompt", value=default_prompt, height=120)

        plan: Optional[Plan] = None
        if cfg.advanced_plan:
            plan = build_plan_ui(st.session_state["agents_cache"])
            st.markdown("#### Request Preview")
            preview = build_request_body(cfg, text, plan)
            st.code(json.dumps(preview, indent=2))

        if st.button("Send", type="primary"):
            if not text.strip():
                st.error("Please enter a prompt.")
            else:
                with st.spinner("Sending request..."):
                    body = build_request_body(cfg, text, plan)
                    resp, err = send_request(cfg, body)
                    st.session_state["last_response"] = (body, resp, err)
                    # Keep history
                    hist = st.session_state["history"]
                    hist.append((text, resp or {"error": err or "unknown"}))
                    st.session_state["history"] = hist[-10:]
                if err:
                    st.error("Request failed. See error below.")
                else:
                    st.toast("Request succeeded", icon="✅")

    with tabs[2]:
        body_resp_err = st.session_state.get("last_response")
        if not body_resp_err:
            st.info("No request yet. Send one from the Ask & Plan tab.")
        else:
            _, resp, err = body_resp_err
            render_response(resp, err)

    # Session history
    with st.expander("Session History (last 10)"):
        for idx, (q, r) in enumerate(st.session_state["history"][:10][::-1], start=1):
            st.markdown(f"**{idx}.** {q}")
            st.code(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()


