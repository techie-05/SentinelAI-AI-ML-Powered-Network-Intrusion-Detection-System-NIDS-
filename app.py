import time
import queue
from collections import deque
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from scapy.all import AsyncSniffer, IP, TCP, UDP, ICMP

from sentinel.database import init_db, read_flows, read_events
from sentinel.capture import LiveCapture
from sentinel.model import train_demo_baseline
from sentinel.phase3_capture import Phase3LiveCapture
from sentinel.phase3_store import Phase3Store


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
PHASE3_DB_PATH = Path("data/phase3_live.db")
PHASE3_DISPLAY_LIMIT = 1000

st.set_page_config(
    page_title="SentinelAI | NIDS",
    page_icon="🛡️",
    layout="wide",
)

# Phase 1 database initialization remains unchanged.
init_db()

# Keep the two capture pipelines independent in Streamlit session state.
if "capture" not in st.session_state:
    st.session_state.capture = None

if "phase3_capture" not in st.session_state:
    st.session_state.phase3_capture = None

if "phase3_last_error" not in st.session_state:
    st.session_state.phase3_last_error = None

# Independent metadata-only packet monitor (does not save packet payloads).
if "packet_monitor_queue" not in st.session_state:
    st.session_state.packet_monitor_queue = queue.Queue()
if "packet_monitor_rows" not in st.session_state:
    st.session_state.packet_monitor_rows = deque(maxlen=500)
if "packet_monitor_total" not in st.session_state:
    st.session_state.packet_monitor_total = 0
if "packet_monitor_sniffer" not in st.session_state:
    st.session_state.packet_monitor_sniffer = None
if "packet_monitor_error" not in st.session_state:
    st.session_state.packet_monitor_error = None

def packet_metadata_callback(packet, packet_queue):
    """Queue packet headers/metadata only; never read or store payload bytes."""
    if IP not in packet:
        return

    ip = packet[IP]
    protocol = "OTHER"
    src_port = None
    dst_port = None
    tcp_flags = "-"

    if TCP in packet:
        protocol = "TCP"
        src_port = int(packet[TCP].sport)
        dst_port = int(packet[TCP].dport)
        tcp_flags = str(packet[TCP].flags)
    elif UDP in packet:
        protocol = "UDP"
        src_port = int(packet[UDP].sport)
        dst_port = int(packet[UDP].dport)
    elif ICMP in packet:
        protocol = "ICMP"

    row = {
        "Time": datetime.fromtimestamp(float(packet.time)).strftime("%H:%M:%S.%f")[:-3],
        "Source IP": ip.src,
        "Source Port": src_port if src_port is not None else "-",
        "Destination IP": ip.dst,
        "Destination Port": dst_port if dst_port is not None else "-",
        "Protocol": protocol,
        "Length (bytes)": int(len(packet)),
        "TCP Flags": tcp_flags,
    }
    packet_queue.put(row)


def is_running(capture):
    """Return whether a capture worker thread is currently alive."""
    return bool(
        capture
        and getattr(capture, "thread", None)
        and capture.thread.is_alive()
    )


def load_phase3_predictions():
    """Load recent Phase 3 predictions from the separate Phase 3 database."""
    store = Phase3Store(PHASE3_DB_PATH)
    records = store.recent_predictions(PHASE3_DISPLAY_LIMIT)
    frame = pd.DataFrame(records)

    if not frame.empty:
        frame["timestamp_local"] = (
            pd.to_datetime(frame["timestamp"], unit="s", utc=True)
            .dt.tz_convert("Asia/Kolkata")
        )
        frame["attack_probability_percent"] = (
            pd.to_numeric(frame["attack_probability"], errors="coerce") * 100
        )

    return frame


# ---------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------
st.title("🛡️ SentinelAI")
st.caption(
    "Real-time AI/ML Network Intrusion Detection & Threat Analytics"
)

# ---------------------------------------------------------------------
# Sidebar: independent Phase 1 and Phase 3 controls
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("Network configuration")
    iface = st.text_input(
        "Network interface (blank = default)",
        value="",
        help="Example: Wi-Fi. Both capture pipelines use this interface.",
    )

    st.divider()
    st.subheader("Phase 1 — Rule-based NIDS")
    window = st.slider(
        "Flow inactivity window (seconds)",
        3,
        30,
        10,
        key="phase1_window",
    )

    p1_start, p1_stop = st.columns(2)

    if p1_start.button("▶ Start", key="phase1_start", use_container_width=True):
        try:
            if not is_running(st.session_state.capture):
                cap = LiveCapture(
                    interface=iface.strip() or None,
                    window_seconds=window,
                )
                cap.start()
                st.session_state.capture = cap
                st.success("Phase 1 capture started.")
            else:
                st.info("Phase 1 capture is already running.")
        except Exception as exc:
            st.error(f"Could not start Phase 1 capture: {exc}")

    if p1_stop.button("■ Stop", key="phase1_stop", use_container_width=True):
        if st.session_state.capture:
            try:
                st.session_state.capture.stop()
                st.success("Phase 1 capture stopped.")
            except Exception as exc:
                st.error(f"Phase 1 stop error: {exc}")

    if st.button("Train demo baseline", use_container_width=True):
        try:
            train_demo_baseline()
            st.success("Demo baseline trained and saved.")
        except Exception as exc:
            st.error(f"Baseline training failed: {exc}")

    st.divider()
    st.subheader("Phase 3 — CICIDS2017 ML NIDS")

    p3_start, p3_stop = st.columns(2)

    if p3_start.button(
        "▶ Start ML",
        key="phase3_start",
        use_container_width=True,
    ):
        try:
            if not is_running(st.session_state.phase3_capture):
                cap = Phase3LiveCapture(
                    interface=iface.strip() or None,
                    db_path=PHASE3_DB_PATH,
                )
                cap.start()
                st.session_state.phase3_capture = cap
                st.session_state.phase3_last_error = None
                st.success("Phase 3 ML capture started.")
            else:
                st.info("Phase 3 ML capture is already running.")
        except Exception as exc:
            st.session_state.phase3_last_error = str(exc)
            st.error(f"Could not start Phase 3 capture: {exc}")

    if p3_stop.button(
        "■ Stop ML",
        key="phase3_stop",
        use_container_width=True,
    ):
        if st.session_state.phase3_capture:
            try:
                st.session_state.phase3_capture.stop(join_timeout=20.0)
                st.success("Phase 3 ML capture stopped.")
            except Exception as exc:
                st.session_state.phase3_last_error = str(exc)
                st.error(f"Phase 3 stop error: {exc}")

    st.warning(
        "Capture only traffic on networks/devices you own or are explicitly "
        "authorized to monitor."
    )
    st.caption(
        "Windows live capture requires Npcap and an elevated terminal."
    )

# ---------------------------------------------------------------------
# Phase 1 data and metrics — original dashboard functionality
# ---------------------------------------------------------------------
flows = pd.DataFrame([dict(r) for r in read_flows(1500)])
events = pd.DataFrame([dict(r) for r in read_events(500)])

total = len(flows)
alerts = (
    int((flows["verdict"] == "SUSPICIOUS").sum())
    if total and "verdict" in flows.columns
    else 0
)
anoms = (
    int(flows["ml_anomaly"].sum())
    if total and "ml_anomaly" in flows.columns
    else 0
)

st.subheader("Phase 1 — Rule-based detection")
a, b, c, d = st.columns(4)
a.metric("Flows loaded", total)
b.metric("Suspicious flows", alerts)
c.metric("ML anomalies", anoms)
d.metric(
    "Capture status",
    "RUNNING" if is_running(st.session_state.capture) else "STOPPED",
)

if st.session_state.capture and st.session_state.capture.error:
    st.error("Phase 1 capture error: " + str(st.session_state.capture.error))

# ---------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Phase 1: Live traffic",
        "Phase 1: Security alerts",
        "Phase 3: ML detection",
        "About & limitations",
        "Live Packet Monitor",
    ]
)

with tab1:
    st.subheader("Phase 1 live traffic")

    if not flows.empty:
        left, right = st.columns(2)

        with left:
            if "severity" in flows.columns:
                fig = px.histogram(
                    flows,
                    x="severity",
                    color="severity",
                    title="Flow severity distribution",
                )
                st.plotly_chart(fig, use_container_width=True)

        with right:
            required = {
                "packets_per_second",
                "bytes_per_second",
                "verdict",
            }
            if required.issubset(flows.columns):
                hover_cols = [
                    col
                    for col in ["src_ip", "dst_ip", "protocol", "dst_port"]
                    if col in flows.columns
                ]
                fig = px.scatter(
                    flows,
                    x="packets_per_second",
                    y="bytes_per_second",
                    color="verdict",
                    hover_data=hover_cols,
                    title="Network flow behaviour",
                )
                st.plotly_chart(fig, use_container_width=True)

        display_cols = [
            col
            for col in [
                "timestamp",
                "src_ip",
                "dst_ip",
                "protocol",
                "dst_port",
                "packet_count",
                "byte_count",
                "anomaly_score",
                "severity",
                "verdict",
                "rule_alerts",
            ]
            if col in flows.columns
        ]
        st.dataframe(
            flows[display_cols],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No Phase 1 flows yet. Start Phase 1 capture or load the offline demo.")

with tab2:
    st.subheader("Phase 1 security alerts")

    if not events.empty:
        st.dataframe(events, use_container_width=True, hide_index=True)
    else:
        st.info("No Phase 1 security events recorded.")

with tab3:
    st.subheader("Phase 3 — CICIDS2017 Random Forest live inference")
    st.caption(
        "Experimental ML pipeline. This is separate from Phase 1 and uses "
        "its own capture worker and SQLite database."
    )

    phase3_running = is_running(st.session_state.phase3_capture)
    p3_capture = st.session_state.phase3_capture

    try:
        predictions = load_phase3_predictions()
        phase3_load_error = None
    except Exception as exc:
        predictions = pd.DataFrame()
        phase3_load_error = str(exc)

    if phase3_load_error:
        st.error(f"Could not read Phase 3 prediction database: {phase3_load_error}")

    loaded_count = len(predictions)
    benign_count = (
        int((predictions["prediction"] == "BENIGN").sum())
        if loaded_count and "prediction" in predictions.columns
        else 0
    )
    attack_count = (
        int((predictions["prediction"] == "ATTACK").sum())
        if loaded_count and "prediction" in predictions.columns
        else 0
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Capture status", "RUNNING" if phase3_running else "STOPPED")
    m2.metric("Packets this session", getattr(p3_capture, "packet_total", 0) if p3_capture else 0)
    m3.metric("Predictions this session", getattr(p3_capture, "prediction_total", 0) if p3_capture else 0)
    m4.metric("Records loaded (latest 1,000)", loaded_count)

    m5, m6 = st.columns(2)
    m5.metric("BENIGN predictions (loaded)", benign_count)
    m6.metric("ATTACK predictions (loaded)", attack_count)

    if st.session_state.phase3_last_error:
        st.error("Phase 3 error: " + st.session_state.phase3_last_error)
    elif p3_capture and p3_capture.error:
        st.error("Phase 3 capture error: " + str(p3_capture.error))

    st.caption(f"Database: {PHASE3_DB_PATH}")

    if st.button("↻ Refresh Phase 3 data", key="phase3_refresh"):
        st.rerun()

    if not predictions.empty:
        if "prediction" in predictions.columns:
            left, right = st.columns(2)

            with left:
                counts = (
                    predictions["prediction"]
                    .value_counts()
                    .rename_axis("prediction")
                    .reset_index(name="count")
                )
                fig = px.bar(
                    counts,
                    x="prediction",
                    y="count",
                    color="prediction",
                    title="ML prediction distribution (latest loaded records)",
                )
                st.plotly_chart(fig, use_container_width=True)

            with right:
                if "attack_probability_percent" in predictions.columns:
                    fig = px.histogram(
                        predictions,
                        x="attack_probability_percent",
                        color="prediction",
                        nbins=20,
                        title="Attack probability distribution",
                        labels={
                            "attack_probability_percent": "Attack probability (%)"
                        },
                    )
                    st.plotly_chart(fig, use_container_width=True)

        display_cols = [
            col
            for col in [
                "timestamp_local",
                "src_ip",
                "src_port",
                "dst_ip",
                "dst_port",
                "protocol",
                "prediction",
                "attack_probability_percent",
            ]
            if col in predictions.columns
        ]

        st.markdown("**Recent Phase 3 flow predictions**")
        st.dataframe(
            predictions[display_cols],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(
            "No Phase 3 predictions are stored yet. Start Phase 3 ML capture, "
            "allow flows to become inactive, then refresh this tab."
        )

    st.warning(
        "The model's attack probability is a model score, not a calibrated "
        "real-world probability. BENIGN/ATTACK results must be interpreted "
        "with the current experimental feature-parity limitations."
    )

@st.fragment(run_every=1)
def render_live_packet_monitor():
    st.subheader("Live Packet Monitor — Metadata Only")
    st.caption(
        "Displays IPv4 packet headers only. Packet payload/content is not read, "
        "displayed, or saved. The table keeps the latest 500 packets in memory."
    )

    monitor = st.session_state.packet_monitor_sniffer
    is_monitoring = bool(monitor and getattr(monitor, "running", False))
    start_col, stop_col, status_col = st.columns([1, 1, 2])

    if start_col.button("▶ Start Monitoring", key="packet_monitor_start",
                        disabled=is_monitoring, use_container_width=True):
        try:
            selected_iface = iface.strip() or None
            packet_queue = st.session_state.packet_monitor_queue
            sniffer = AsyncSniffer(
                iface=selected_iface,
                filter="ip",
                prn=lambda packet, q=packet_queue: packet_metadata_callback(packet, q),
                store=False,
            )
            sniffer.start()
            st.session_state.packet_monitor_sniffer = sniffer
            st.session_state.packet_monitor_error = None
            st.rerun()
        except Exception as exc:
            st.session_state.packet_monitor_error = str(exc)

    if stop_col.button("■ Stop Monitoring", key="packet_monitor_stop",
                       disabled=not is_monitoring, use_container_width=True):
        try:
            monitor.stop()
            st.session_state.packet_monitor_sniffer = None
            st.rerun()
        except Exception as exc:
            st.session_state.packet_monitor_error = str(exc)

    if st.session_state.packet_monitor_error:
        st.error("Packet monitor error: " + st.session_state.packet_monitor_error)

    # Drain packets captured since the previous one-second fragment refresh.
    packet_queue = st.session_state.packet_monitor_queue
    while True:
        try:
            row = packet_queue.get_nowait()
        except queue.Empty:
            break
        st.session_state.packet_monitor_rows.appendleft(row)
        st.session_state.packet_monitor_total += 1

    monitor = st.session_state.packet_monitor_sniffer
    running = bool(monitor and getattr(monitor, "running", False))
    c1, c2, c3 = st.columns(3)
    c1.metric("Monitoring", "LIVE" if running else "STOPPED")
    c2.metric("Packets captured", st.session_state.packet_monitor_total)
    c3.metric("Packets displayed", len(st.session_state.packet_monitor_rows))

    if st.session_state.packet_monitor_rows:
        st.dataframe(
            list(st.session_state.packet_monitor_rows),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No packets captured yet. Select Start Monitoring to begin.")

    st.caption(
        "Monitoring is passive and limited to IPv4 packets visible on the selected "
        "network interface. Run the terminal as Administrator on Windows with Npcap installed."
    )

with tab5:
    render_live_packet_monitor()

with tab4:
    st.subheader("Architecture and limitations")

    st.markdown(
        """
**Phase 1 pipeline:** packet capture → flow aggregation → feature extraction
→ Isolation Forest anomaly scoring → explainable rules → SQLite event store
→ dashboard.

**Phase 3 pipeline:** IPv4 TCP/UDP packet capture → bidirectional flow
aggregation → 20-feature extraction → CICIDS2017-trained Random Forest
inference → separate SQLite prediction store → ML dashboard.

**Separation:** Phase 3 uses `sentinel/phase3_capture.py` and
`data/phase3_live.db`. Phase 1 continues to use `sentinel/capture.py` and
its existing database. The two capture controls are independent.

**Dataset limitation:** Phase 3 was trained and evaluated on a stratified
random split of CICIDS2017 data. This is an offline benchmark, not proof
of generalization to unseen days or real networks.

**Feature-parity limitation:** matching feature names does not guarantee
that live calculations match CICFlowMeter's packet direction, flow
duration, packet length, timeout, and rate conventions. Validate these
before treating live model scores as reliable.

**Detection limitation:** this application is a passive monitoring tool.
It does not block traffic or perform active scanning. The Phase 3 model
is experimental and must not be described as production validated.
        """
    )

st.caption(
    "Refresh the page or use the Phase 3 refresh button to view newly "
    "persisted predictions. Phase 3 displays at most the latest 1,000 records."
)

# Preserve the short delay from the original dashboard.
time.sleep(0.1)
