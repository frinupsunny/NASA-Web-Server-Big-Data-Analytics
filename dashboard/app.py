"""
NASA Web Server Big Data Analytics
High-Performance Distributed Log Intelligence Platform
Technologies: Apache Hadoop, Apache Spark, Apache Hive, Streamlit, Plotly
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# 1. APPLICATION & PAGE CONFIGURATION
# ==============================================================================

st.set_page_config(
    page_title="NASA Web Server Analytics",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent

# Enterprise Dark Theme Palette
BG_DARK = "#0b1120"
SURFACE_CARD = "#111827"
SURFACE_CARD_HOVER = "#162032"
BORDER_CARD = "rgba(59, 130, 246, 0.2)"
BORDER_CARD_ACCENT = "rgba(6, 182, 212, 0.4)"

TEXT_WHITE = "#f8fafc"
TEXT_SLATE = "#94a3b8"
TEXT_MUTED = "#64748b"

ACCENT_BLUE = "#3b82f6"
ACCENT_CYAN = "#06b6d4"
ACCENT_PURPLE = "#8b5cf6"
ACCENT_GREEN = "#10b981"
ACCENT_AMBER = "#f59e0b"
ACCENT_RED = "#ef4444"

STATUS_DESCRIPTIONS = {
    200: "200 OK (Success)",
    302: "302 Found (Temporary Redirect)",
    304: "304 Not Modified (Cached)",
    403: "403 Forbidden (Client Error)",
    404: "404 Not Found (Client Error)",
    500: "500 Internal Server Error",
    501: "501 Not Implemented (Server Error)",
}

DATASET_SPECS = {
    "status": ("status_summary.tsv", ("Status Code", "Requests"), ("Status Code", "Requests")),
    "pages": ("top_pages.tsv", ("URL", "Requests"), ("Requests",)),
    "hourly": ("hourly_traffic.tsv", ("Hour", "Requests"), ("Hour", "Requests")),
    "hosts": ("top_hosts.tsv", ("Host", "Requests"), ("Requests",)),
    "methods": ("http_methods.tsv", ("Method", "Requests"), ("Requests",)),
}

# ==============================================================================
# 2. DATA INGESTION & ROBUST PARSING
# ==============================================================================

@st.cache_data(show_spinner=False)
def load_tsv(path_text: str, columns: Tuple[str, ...], numeric_columns: Tuple[str, ...], modified_ns: int) -> Tuple[pd.DataFrame, int, Optional[str]]:
    """Safely load headerless TSV rows from Hive, ignoring warnings and malformed lines."""
    del modified_ns
    path = Path(path_text)
    records: List[Dict[str, Any]] = []
    skipped = 0

    try:
        raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        return pd.DataFrame(columns=list(columns)), 0, str(exc)

    for line in raw_text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        # Filter Hive diagnostics
        if clean.startswith("WARN:") or clean.startswith("INFO:") or "SLF4J" in clean:
            skipped += 1
            continue

        fields = [f.strip() for f in clean.split("\t")]
        if len(fields) != len(columns):
            skipped += 1
            continue

        row = dict(zip(columns, fields))
        valid = True
        for col in numeric_columns:
            val = pd.to_numeric(row[col].replace(",", ""), errors="coerce")
            if pd.isna(val):
                valid = False
                break
            row[col] = int(val) if float(val).is_integer() else float(val)

        if valid:
            records.append(row)
        else:
            skipped += 1

    df = pd.DataFrame.from_records(records, columns=list(columns))
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df, skipped, None


@st.cache_data(show_spinner=False)
def load_bandwidth(path_text: str, modified_ns: int) -> Tuple[Optional[float], int, Optional[str]]:
    """Extract numeric bandwidth value from Hive output, ignoring SLF4J warnings."""
    del modified_ns
    path = Path(path_text)
    try:
        raw_text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        return None, 0, str(exc)

    num_pattern = re.compile(r"^\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*$")
    skipped = 0

    for line in raw_text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        if clean.startswith("WARN:") or clean.startswith("INFO:") or "SLF4J" in clean:
            skipped += 1
            continue
        if num_pattern.fullmatch(clean):
            try:
                return float(clean), skipped, None
            except ValueError:
                skipped += 1
        else:
            skipped += 1

    return None, skipped, None


def load_all_data() -> Tuple[Dict[str, pd.DataFrame], Optional[float], List[str]]:
    """Load all 6 analytical datasets."""
    datasets: Dict[str, pd.DataFrame] = {}
    issues: List[str] = []

    for key, (filename, columns, num_cols) in DATASET_SPECS.items():
        file_path = DATA_DIR / filename
        if not file_path.is_file():
            datasets[key] = pd.DataFrame(columns=list(columns))
            issues.append(f"Missing file: {filename}")
            continue

        df, skipped, err = load_tsv(str(file_path), columns, num_cols, file_path.stat().st_mtime_ns)
        datasets[key] = df
        if err:
            issues.append(f"Error reading {filename}: {err}")
        if skipped > 0:
            issues.append(f"Filtered {skipped} non-data line(s) in {filename}.")

    bw_path = DATA_DIR / "bandwidth.tsv"
    if not bw_path.is_file():
        bw_val = None
        issues.append("Missing file: bandwidth.tsv")
    else:
        bw_val, skipped_bw, bw_err = load_bandwidth(str(bw_path), bw_path.stat().st_mtime_ns)
        if bw_err:
            issues.append(f"Error reading bandwidth.tsv: {bw_err}")
        if skipped_bw > 0:
            issues.append(f"Filtered {skipped_bw} diagnostic log line(s) in bandwidth.tsv.")

    return datasets, bw_val, issues


# ==============================================================================
# 3. ANALYTICAL CALCULATIONS
# ==============================================================================

def compute_metrics(datasets: Dict[str, pd.DataFrame], bandwidth_bytes: Optional[float]) -> Dict[str, Any]:
    """Calculate all key summary metrics from the analytical results."""
    status_df = datasets["status"]
    hourly_df = datasets["hourly"]
    pages_df = datasets["pages"]
    hosts_df = datasets["hosts"]
    methods_df = datasets["methods"]

    total_requests = int(status_df["Requests"].sum()) if not status_df.empty else 0
    if total_requests == 0 and not hourly_df.empty:
        total_requests = int(hourly_df["Requests"].sum())

    # Status Breakdown
    if not status_df.empty:
        req_200 = int(status_df.loc[status_df["Status Code"] == 200, "Requests"].sum())
        redirect_req = int(status_df.loc[status_df["Status Code"].between(300, 399), "Requests"].sum())
        client_err = int(status_df.loc[status_df["Status Code"].between(400, 499), "Requests"].sum())
        server_err = int(status_df.loc[status_df["Status Code"].between(500, 599), "Requests"].sum())
        failed_req = client_err + server_err
        cached_304 = int(status_df.loc[status_df["Status Code"] == 304, "Requests"].sum())
        err_404 = int(status_df.loc[status_df["Status Code"] == 404, "Requests"].sum())
    else:
        req_200 = redirect_req = client_err = server_err = failed_req = cached_304 = err_404 = 0

    succ_pct = (req_200 / total_requests * 100) if total_requests else 0.0
    redirect_pct = (redirect_req / total_requests * 100) if total_requests else 0.0
    failed_pct = (failed_req / total_requests * 100) if total_requests else 0.0
    cached_pct = (cached_304 / total_requests * 100) if total_requests else 0.0

    # Bandwidth
    bw_val = bandwidth_bytes or 0.0
    bw_mib = bw_val / (1024 ** 2)
    bw_gib = bw_val / (1024 ** 3)
    avg_bytes_per_req = (bw_val / total_requests) if total_requests else 0.0
    avg_kib = avg_bytes_per_req / 1024

    # Hourly Traffic
    if not hourly_df.empty:
        hourly_agg = hourly_df.groupby("Hour", as_index=False)["Requests"].sum()
        peak_row = hourly_agg.loc[hourly_agg["Requests"].idxmax()]
        peak_hour = int(peak_row["Hour"])
        peak_requests = int(peak_row["Requests"])
        peak_pct = (peak_requests / total_requests * 100) if total_requests else 0.0

        trough_row = hourly_agg.loc[hourly_agg["Requests"].idxmin()]
        trough_hour = int(trough_row["Hour"])
        trough_requests = int(trough_row["Requests"])

        # Business hours traffic (08:00 - 17:00 UTC)
        biz_req = int(hourly_agg.loc[hourly_agg["Hour"].between(8, 17), "Requests"].sum())
        biz_pct = (biz_req / total_requests * 100) if total_requests else 0.0
    else:
        peak_hour = peak_requests = peak_pct = trough_hour = trough_requests = biz_req = biz_pct = 0

    # Top Page & Top Host
    if not pages_df.empty:
        pages_sorted = pages_df.sort_values("Requests", ascending=False)
        top_page = str(pages_sorted.iloc[0]["URL"])
        top_page_req = int(pages_sorted.iloc[0]["Requests"])
        top_page_pct = (top_page_req / total_requests * 100) if total_requests else 0.0
        top_10_pages_req = int(pages_sorted.head(10)["Requests"].sum())
        top_10_pages_pct = (top_10_pages_req / total_requests * 100) if total_requests else 0.0
        img_req = int(pages_sorted[pages_sorted["URL"].str.contains(r"\.(?:gif|jpg|jpeg|png)$", case=False, regex=True)]["Requests"].sum())
        img_pct = (img_req / top_10_pages_req * 100) if top_10_pages_req else 0.0
    else:
        top_page = "N/A"
        top_page_req = top_page_pct = top_10_pages_req = top_10_pages_pct = img_req = img_pct = 0

    if not hosts_df.empty:
        hosts_sorted = hosts_df.sort_values("Requests", ascending=False)
        top_host = str(hosts_sorted.iloc[0]["Host"])
        top_host_req = int(hosts_sorted.iloc[0]["Requests"])
        top_host_pct = (top_host_req / total_requests * 100) if total_requests else 0.0
        top_10_hosts_req = int(hosts_sorted.head(10)["Requests"].sum())
        top_10_hosts_pct = (top_10_hosts_req / total_requests * 100) if total_requests else 0.0
        prodigy_req = int(hosts_sorted[hosts_sorted["Host"].str.contains("prodigy", case=False)]["Requests"].sum())
        aol_req = int(hosts_sorted[hosts_sorted["Host"].str.contains("aol", case=False)]["Requests"].sum())
    else:
        top_host = "N/A"
        top_host_req = top_host_pct = top_10_hosts_req = top_10_hosts_pct = prodigy_req = aol_req = 0

    # Methods
    get_req = int(methods_df.loc[methods_df["Method"] == "GET", "Requests"].sum()) if not methods_df.empty else 0
    head_req = int(methods_df.loc[methods_df["Method"] == "HEAD", "Requests"].sum()) if not methods_df.empty else 0
    post_req = int(methods_df.loc[methods_df["Method"] == "POST", "Requests"].sum()) if not methods_df.empty else 0

    get_pct = (get_req / total_requests * 100) if total_requests else 0.0
    head_pct = (head_req / total_requests * 100) if total_requests else 0.0
    post_pct = (post_req / total_requests * 100) if total_requests else 0.0

    return {
        "total_requests": total_requests,
        "req_200": req_200,
        "succ_pct": succ_pct,
        "redirect_req": redirect_req,
        "redirect_pct": redirect_pct,
        "failed_req": failed_req,
        "failed_pct": failed_pct,
        "cached_304": cached_304,
        "cached_pct": cached_pct,
        "client_err": client_err,
        "server_err": server_err,
        "err_404": err_404,
        "bw_val": bw_val,
        "bw_mib": bw_mib,
        "bw_gib": bw_gib,
        "avg_bytes_per_req": avg_bytes_per_req,
        "avg_kib": avg_kib,
        "peak_hour": peak_hour,
        "peak_requests": peak_requests,
        "peak_pct": peak_pct,
        "trough_hour": trough_hour,
        "trough_requests": trough_requests,
        "biz_req": biz_req,
        "biz_pct": biz_pct,
        "top_page": top_page,
        "top_page_req": top_page_req,
        "top_page_pct": top_page_pct,
        "top_10_pages_req": top_10_pages_req,
        "top_10_pages_pct": top_10_pages_pct,
        "img_req": img_req,
        "img_pct": img_pct,
        "top_host": top_host,
        "top_host_req": top_host_req,
        "top_host_pct": top_host_pct,
        "top_10_hosts_req": top_10_hosts_req,
        "top_10_hosts_pct": top_10_hosts_pct,
        "prodigy_req": prodigy_req,
        "aol_req": aol_req,
        "get_req": get_req,
        "get_pct": get_pct,
        "head_req": head_req,
        "head_pct": head_pct,
        "post_req": post_req,
        "post_pct": post_pct,
    }


# ==============================================================================
# 4. PLOTLY VISUALIZATIONS (PREMIUM DARK NAVY THEME)
# ==============================================================================

def style_chart(fig: go.Figure, height: int = 370) -> go.Figure:
    """Apply consistent, high-contrast dark theme styling across all Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        font=dict(family="Inter, -apple-system, Segoe UI, Roboto, sans-serif", size=12, color=TEXT_WHITE),
        height=height,
        margin=dict(l=16, r=18, t=28, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor="#1e293b",
            bordercolor="rgba(59, 130, 246, 0.4)",
            font=dict(color=TEXT_WHITE, family="Inter, sans-serif", size=12),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(255, 255, 255, 0.06)",
        linecolor="rgba(255, 255, 255, 0.12)",
        zerolinecolor="rgba(255, 255, 255, 0.08)",
        tickfont=dict(color=TEXT_SLATE, size=11),
        title_font=dict(color=TEXT_SLATE, size=12),
    )
    fig.update_yaxes(
        gridcolor="rgba(255, 255, 255, 0.06)",
        linecolor="rgba(255, 255, 255, 0.12)",
        zerolinecolor="rgba(255, 255, 255, 0.08)",
        tickfont=dict(color=TEXT_SLATE, size=11),
        title_font=dict(color=TEXT_SLATE, size=12),
    )
    return fig


def plot_status_donut(status_df: pd.DataFrame) -> go.Figure:
    """
    HTTP Status Code Distribution Donut Chart.
    Fixes label overlap by displaying inside percentages only on major slices (>= 2%).
    """
    if status_df.empty:
        return go.Figure()

    df = status_df.sort_values("Requests", ascending=False).copy()
    total_req = int(df["Requests"].sum())
    df["Pct"] = df["Requests"] / total_req * 100

    # Custom text: display only on slices >= 2% to eliminate text collision!
    custom_texts = [
        f"<b>{int(row['Status Code'])}</b><br>{row['Pct']:.1f}%" if row["Pct"] >= 2.0 else ""
        for _, row in df.iterrows()
    ]
    labels = [STATUS_DESCRIPTIONS.get(int(code), f"HTTP {code}") for code in df["Status Code"]]

    # Semantic color palette
    color_map = {
        200: ACCENT_GREEN,  # 200 OK
        304: ACCENT_BLUE,   # 304 Cache Hit
        302: ACCENT_PURPLE, # 302 Redirect
        404: ACCENT_AMBER,  # 404 Not Found
        403: "#f97316",     # 403 Forbidden
        500: ACCENT_RED,    # 500 Server Error
        501: "#b91c1c",     # 501 Not Implemented
    }
    colors = [color_map.get(int(c), "#94a3b8") for c in df["Status Code"]]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=df["Requests"],
            text=custom_texts,
            textinfo="text",
            textposition="inside",
            insidetextorientation="horizontal",
            hole=0.64,
            marker=dict(colors=colors, line=dict(color=SURFACE_CARD, width=2.5)),
            hovertemplate="<b>%{label}</b><br>Requests: <b>%{value:,}</b><br>Percentage: <b>%{percent}</b><extra></extra>",
            sort=False,
        )
    )

    fig.update_layout(
        annotations=[
            dict(
                text=f"<span style='font-size:22px; font-weight:800; color:{TEXT_WHITE};'>{total_req:,}</span><br>"
                     f"<span style='font-size:11px; letter-spacing:0.06em; color:{TEXT_MUTED}; font-weight:600;'>HTTP REQUESTS</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
        ],
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=TEXT_SLATE),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return style_chart(fig, height=380)


def plot_hourly_traffic(hourly_df: pd.DataFrame) -> go.Figure:
    """24-Hour Traffic Progression interactive spline area chart highlighting peak volume."""
    if hourly_df.empty:
        return go.Figure()

    agg = hourly_df.groupby("Hour", as_index=False)["Requests"].sum().sort_values("Hour").reset_index(drop=True)
    full_hours = pd.DataFrame({"Hour": list(range(24))})
    merged = full_hours.merge(agg, on="Hour", how="left").fillna(0)
    merged["Requests"] = merged["Requests"].astype(int)

    peak_idx = merged["Requests"].idxmax()
    peak_hr = int(merged.loc[peak_idx, "Hour"])
    peak_val = int(merged.loc[peak_idx, "Requests"])
    mean_val = float(merged["Requests"].mean())

    fig = go.Figure()

    # Main Area Trace
    fig.add_trace(
        go.Scatter(
            x=merged["Hour"],
            y=merged["Requests"],
            mode="lines+markers",
            name="Traffic",
            line=dict(color=ACCENT_BLUE, width=3, shape="spline"),
            marker=dict(size=5, color=ACCENT_CYAN, line=dict(color=BG_DARK, width=1.5)),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.16)",
            customdata=[f"{h:02d}:00 UTC" for h in merged["Hour"]],
            hovertemplate="Time: <b>%{customdata}</b><br>Requests: <b>%{y:,}</b><extra></extra>",
        )
    )

    # Daily Average Baseline
    fig.add_trace(
        go.Scatter(
            x=[0, 23],
            y=[mean_val, mean_val],
            mode="lines",
            name=f"Daily Mean ({mean_val:,.0f} req/hr)",
            line=dict(color="rgba(148, 163, 184, 0.45)", width=1.5, dash="dash"),
            hoverinfo="skip",
        )
    )

    # Highlight Peak Hour
    fig.add_trace(
        go.Scatter(
            x=[peak_hr],
            y=[peak_val],
            mode="markers+text",
            name="Peak Hour",
            marker=dict(size=12, color=ACCENT_AMBER, symbol="star", line=dict(color=BG_DARK, width=1.5)),
            text=[f"Peak: {peak_val:,} req ({peak_hr:02d}:00)"],
            textposition="top center",
            textfont=dict(color=ACCENT_AMBER, size=11, family="Inter, sans-serif"),
            hovertemplate=f"<b>Peak Hour: {peak_hr:02d}:00 UTC</b><br>Requests: <b>{peak_val:,}</b><extra></extra>",
        )
    )

    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=TEXT_SLATE),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        title_text="Time of Day (UTC)",
        tickmode="array",
        tickvals=list(range(24)),
        ticktext=[f"{h:02d}:00" for h in range(24)],
    )
    fig.update_yaxes(title_text="Requests Processed", tickformat=",d")
    return style_chart(fig, height=380)


def plot_top_pages(pages_df: pd.DataFrame) -> go.Figure:
    """Top 10 Requested Pages horizontal bar chart sorted descending."""
    if pages_df.empty:
        return go.Figure()

    top10 = pages_df.sort_values("Requests", ascending=False).head(10)
    top10_asc = top10.sort_values("Requests", ascending=True).reset_index(drop=True)

    fig = go.Figure(
        go.Bar(
            x=top10_asc["Requests"],
            y=top10_asc["URL"],
            orientation="h",
            marker=dict(
                color=top10_asc["Requests"],
                colorscale=[[0, "rgba(59, 130, 246, 0.75)"], [1, "rgba(6, 182, 212, 1)"]],
                line=dict(color="rgba(255, 255, 255, 0.1)", width=1),
            ),
            text=top10_asc["Requests"].apply(lambda v: f"{v:,}"),
            textposition="outside",
            textfont=dict(size=11, color=TEXT_WHITE),
            customdata=top10_asc["URL"],
            hovertemplate="Endpoint: <b>%{customdata}</b><br>Hits: <b>%{x:,}</b><extra></extra>",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(title_text="Request Count", tickformat=",d")
    fig.update_yaxes(title_text=None, automargin=True, tickfont=dict(size=11, color=TEXT_WHITE))
    return style_chart(fig, height=max(360, 32 * len(top10_asc) + 70))


def plot_top_visitors(hosts_df: pd.DataFrame) -> go.Figure:
    """Top 10 Active Visitors horizontal bar chart sorted descending."""
    if hosts_df.empty:
        return go.Figure()

    top10 = hosts_df.sort_values("Requests", ascending=False).head(10)
    top10_asc = top10.sort_values("Requests", ascending=True).reset_index(drop=True)

    max_req = top10_asc["Requests"].max()
    colors = [ACCENT_CYAN if r == max_req else ACCENT_BLUE for r in top10_asc["Requests"]]

    fig = go.Figure(
        go.Bar(
            x=top10_asc["Requests"],
            y=top10_asc["Host"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(255, 255, 255, 0.15)", width=1)),
            text=top10_asc["Requests"].apply(lambda v: f"{v:,}"),
            textposition="outside",
            textfont=dict(size=11, color=TEXT_WHITE),
            hovertemplate="Host: <b>%{y}</b><br>Requests: <b>%{x:,}</b><extra></extra>",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(title_text="Request Count", tickformat=",d")
    fig.update_yaxes(title_text=None, automargin=True, tickfont=dict(size=11, color=TEXT_WHITE))
    return style_chart(fig, height=max(360, 32 * len(top10_asc) + 70))


def plot_http_methods(methods_df: pd.DataFrame) -> go.Figure:
    """Comparative bar chart for HTTP request methods."""
    if methods_df.empty:
        return go.Figure()

    df = methods_df.sort_values("Requests", ascending=False).copy()
    total_req = df["Requests"].sum()
    text_labels = [f"{v:,} ({v/total_req*100:.2f}%)" for v in df["Requests"]]

    colors = [ACCENT_CYAN, ACCENT_BLUE, ACCENT_PURPLE]

    fig = go.Figure(
        go.Bar(
            x=df["Method"],
            y=df["Requests"],
            marker=dict(color=colors[:len(df)], line=dict(color="rgba(255, 255, 255, 0.12)", width=1)),
            text=text_labels,
            textposition="outside",
            textfont=dict(size=11, color=TEXT_WHITE),
            hovertemplate="Method: <b>%{x}</b><br>Requests: <b>%{y:,}</b><extra></extra>",
            cliponaxis=False,
        )
    )
    fig.update_xaxes(title_text="HTTP Method")
    fig.update_yaxes(title_text="Total Calls", tickformat=",d")
    return style_chart(fig, height=350)


# ==============================================================================
# 5. UI COMPONENTS & CSS STYLING
# ==============================================================================

def inject_theme_css() -> None:
    """Inject responsive, high-contrast dark theme styling."""
    st.markdown(
        f"""
        <style>
        :root {{
            color-scheme: dark;
        }}
        .stApp {{
            background-color: {BG_DARK};
            color: {TEXT_WHITE};
            font-family: 'Inter', -apple-system, Segoe UI, Roboto, sans-serif;
        }}
        [data-testid="stHeader"] {{
            background: rgba(11, 17, 32, 0.9);
            backdrop-filter: blur(8px);
        }}
        [data-testid="stSidebar"] {{
            background-color: #0d1527;
            border-right: 1px solid rgba(77, 141, 255, 0.15);
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label {{
            color: #cbd5e1 !important;
            font-weight: 500;
        }}
        .block-container {{
            max-width: 1480px;
            padding-top: 1.5rem;
            padding-bottom: 3.5rem;
        }}

        /* Header Banner */
        .project-header {{
            background: linear-gradient(135deg, #111c35 0%, #0d1629 100%);
            border: 1px solid {BORDER_CARD};
            border-radius: 12px;
            padding: 1.4rem 1.8rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        }}
        .project-tag {{
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            color: {ACCENT_CYAN};
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }}
        .project-title {{
            font-size: clamp(1.6rem, 2.4vw, 2.1rem);
            font-weight: 800;
            color: #ffffff;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }}
        .project-sub {{
            font-size: 0.95rem;
            color: {TEXT_SLATE};
            margin-bottom: 0.8rem;
            line-height: 1.4;
        }}
        .project-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }}
        .project-meta span {{
            background: rgba(15, 23, 42, 0.7);
            border: 1px solid rgba(77, 141, 255, 0.2);
            border-radius: 6px;
            padding: 0.25rem 0.65rem;
            font-size: 0.76rem;
            color: #cbd5e1;
        }}
        .project-meta b {{
            color: {ACCENT_CYAN};
            margin-right: 4px;
        }}

        /* Metric Cards */
        .kpi-card {{
            background-color: {SURFACE_CARD};
            border: 1px solid {BORDER_CARD};
            border-radius: 10px;
            padding: 1.1rem 1.25rem;
            min-height: 122px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
            margin-bottom: 0.85rem;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }}
        .kpi-card:hover {{
            background-color: {SURFACE_CARD_HOVER};
            border-color: {BORDER_CARD_ACCENT};
        }}
        .kpi-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .kpi-label {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {TEXT_SLATE};
            text-transform: uppercase;
        }}
        .kpi-icon {{
            font-size: 0.95rem;
        }}
        .kpi-val {{
            font-size: 1.7rem;
            font-weight: 800;
            color: #ffffff;
            margin: 0.35rem 0 0.15rem 0;
            line-height: 1.2;
        }}
        .kpi-val-sm {{
            font-size: 1.2rem;
            font-weight: 700;
            color: #ffffff;
            margin: 0.35rem 0 0.15rem 0;
            line-height: 1.2;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}
        .kpi-footer {{
            font-size: 0.76rem;
            color: {TEXT_MUTED};
            display: flex;
            align-items: center;
            gap: 6px;
        }}
        .kpi-badge {{
            display: inline-block;
            font-weight: 600;
            font-size: 0.7rem;
            padding: 0.08rem 0.4rem;
            border-radius: 4px;
        }}
        .badge-green {{ background: rgba(16, 185, 129, 0.15); color: {ACCENT_GREEN}; }}
        .badge-blue {{ background: rgba(59, 130, 246, 0.15); color: {ACCENT_BLUE}; }}
        .badge-amber {{ background: rgba(245, 158, 11, 0.15); color: {ACCENT_AMBER}; }}
        .badge-red {{ background: rgba(239, 68, 68, 0.15); color: {ACCENT_RED}; }}
        .badge-cyan {{ background: rgba(6, 182, 212, 0.15); color: {ACCENT_CYAN}; }}

        /* Observations Box */
        .obs-box {{
            background: linear-gradient(135deg, rgba(17, 24, 39, 0.9) 0%, rgba(15, 23, 42, 0.85) 100%);
            border: 1px solid rgba(59, 130, 246, 0.22);
            border-left: 4px solid {ACCENT_BLUE};
            border-radius: 8px;
            padding: 1.05rem 1.3rem;
            margin: 1.1rem 0 1.4rem 0;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
        }}
        .obs-title {{
            font-size: 0.82rem;
            font-weight: 700;
            color: {ACCENT_CYAN};
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
        }}
        .obs-list {{
            margin: 0;
            padding-left: 1.15rem;
            font-size: 0.86rem;
            color: #d1d5db;
            line-height: 1.55;
        }}
        .obs-list li {{
            margin-bottom: 0.35rem;
        }}
        .obs-list b {{
            color: #ffffff;
        }}

        /* Chart Card Container */
        .chart-card {{
            background-color: {SURFACE_CARD};
            border: 1px solid {BORDER_CARD};
            border-radius: 10px;
            padding: 1.15rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
        }}
        .chart-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 0.15rem;
        }}
        .chart-sub {{
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            margin-bottom: 0.75rem;
        }}

        /* Buttons & Tables */
        div[data-testid="stDownloadButton"] button {{
            background: rgba(59, 130, 246, 0.12);
            border: 1px solid rgba(59, 130, 246, 0.4);
            color: #93c5fd;
            font-weight: 600;
            font-size: 0.8rem;
            border-radius: 6px;
            padding: 0.35rem 0.85rem;
            transition: all 0.15s ease;
        }}
        div[data-testid="stDownloadButton"] button:hover {{
            background: rgba(59, 130, 246, 0.25);
            border-color: {ACCENT_BLUE};
            color: #ffffff;
        }}
        div[data-testid="stExpander"] {{
            background-color: {SURFACE_CARD};
            border: 1px solid {BORDER_CARD};
            border-radius: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render top enterprise project header banner."""
    st.markdown(
        """
        <div class="project-header">
            <div class="project-tag">NASA Kennedy Space Center · Big Data Analytics</div>
            <div class="project-title">NASA Web Server Analytics</div>
            <div class="project-sub">
                Distributed batch processing and log intelligence across 150,000 HTTP access records using Apache Hadoop HDFS, Apache Spark, and Apache Hive.
            </div>
            <div class="project-meta">
                <span><b>Dataset:</b> NASA HTTP Access Logs</span>
                <span><b>Events:</b> 150,000 Records</span>
                <span><b>Storage:</b> Hadoop HDFS</span>
                <span><b>Engine:</b> Apache Spark</span>
                <span><b>Warehouse:</b> Apache Hive OLAP</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_all_kpis(m: Dict[str, Any]) -> None:
    """Render all 8 KPI cards in a balanced 4x2 grid."""
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Total Requests</span><span class="kpi-icon">🌐</span></div>
                <div class="kpi-val">{m['total_requests']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-blue">100%</span><span>All logged requests</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Successful (200)</span><span class="kpi-icon">✓</span></div>
                <div class="kpi-val">{m['req_200']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-green">{m['succ_pct']:.2f}%</span><span>HTTP 200 OK</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Redirects (3xx)</span><span class="kpi-icon">⇄</span></div>
                <div class="kpi-val">{m['redirect_req']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-cyan">{m['redirect_pct']:.2f}%</span><span>Cached (304) & Relocated</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Failed Requests</span><span class="kpi-icon">⚠</span></div>
                <div class="kpi-val">{m['failed_req']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-red">{m['failed_pct']:.2f}%</span><span>4xx & 5xx errors</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Total Bandwidth</span><span class="kpi-icon">💾</span></div>
                <div class="kpi-val">{m['bw_gib']:.2f} <span style="font-size:1rem; color:{TEXT_SLATE};">GiB</span></div>
                <div class="kpi-footer"><span class="kpi-badge badge-blue">{m['bw_mib']:,.1f} MiB</span><span>{m['bw_val']:,.0f} B</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c6:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Peak Traffic Hour</span><span class="kpi-icon">⏰</span></div>
                <div class="kpi-val">{m['peak_hour']:02d}:00 <span style="font-size:1rem; color:{TEXT_SLATE};">UTC</span></div>
                <div class="kpi-footer"><span class="kpi-badge badge-amber">{m['peak_requests']:,} req</span><span>{m['peak_pct']:.2f}% of traffic</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c7:
        short_page = m['top_page'] if len(m['top_page']) <= 24 else m['top_page'][:21] + "..."
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Most Requested Page</span><span class="kpi-icon">📄</span></div>
                <div class="kpi-val-sm" title="{m['top_page']}">{short_page}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-blue">{m['top_page_req']:,} hits</span><span>{m['top_page_pct']:.2f}% of traffic</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c8:
        short_host = m['top_host'] if len(m['top_host']) <= 24 else m['top_host'][:21] + "..."
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Most Active Visitor</span><span class="kpi-icon">👤</span></div>
                <div class="kpi-val-sm" title="{m['top_host']}">{short_host}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-cyan">{m['top_host_req']:,} req</span><span>{m['top_host_pct']:.2f}% of traffic</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_observations(title: str, points: List[str]) -> None:
    """Render a styled observation container."""
    items = "".join([f"<li>{p}</li>" for p in points])
    st.markdown(
        f"""
        <div class="obs-box">
            <div class="obs-title">Analytical Observations · {title}</div>
            <ul class="obs-list">
                {items}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 6. DASHBOARD SECTIONS
# ==============================================================================

def section_overview(datasets: Dict[str, pd.DataFrame], m: Dict[str, Any]) -> None:
    """Section 1: Overview - Executive analytics snapshot."""
    st.subheader("Overview")
    render_all_kpis(m)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1.25], gap="medium")
    with col1:
        st.markdown('<div class="chart-title">HTTP Status Code Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Response code breakdown across all 150,000 requests</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_status_donut(datasets["status"]), use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.markdown('<div class="chart-title">Hourly Traffic Progression (24-Hour Period)</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Diurnal throughput with peak hour highlight and daily average</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_hourly_traffic(datasets["hourly"]), use_container_width=True, config={"displayModeBar": False})

    # Bandwidth Highlights
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Binary Bandwidth</span><span class="kpi-icon">📊</span></div>
                <div class="kpi-val">{m['bw_gib']:.3f} <span style="font-size:1rem; color:{TEXT_SLATE};">GiB</span></div>
                <div class="kpi-footer"><span>{m['bw_mib']:,.2f} MiB transferred</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Raw Byte Volume</span><span class="kpi-icon">🔢</span></div>
                <div class="kpi-val">{m['bw_val']:,.0f} <span style="font-size:1rem; color:{TEXT_SLATE};">bytes</span></div>
                <div class="kpi-footer"><span>Extracted from Hive analytics</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Average Payload</span><span class="kpi-icon">⚡</span></div>
                <div class="kpi-val">{m['avg_kib']:.2f} <span style="font-size:1rem; color:{TEXT_SLATE};">KiB/req</span></div>
                <div class="kpi-footer"><span>{m['avg_bytes_per_req']:,.1f} bytes per transaction</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_observations(
        "Executive Summary",
        [
            f"<b>Dominant Response:</b> <b>HTTP 200 OK</b> represents <b>{m['succ_pct']:.2f}%</b> ({m['req_200']:,} requests), indicating exceptional baseline server health.",
            f"<b>Client-Side Cache Efficiency:</b> <b>HTTP 304 (Not Modified)</b> accounted for <b>{m['cached_304']:,} requests</b> ({m['cached_pct']:.2f}%), significantly conserving server compute and egress bandwidth.",
            f"<b>Diurnal Load Swing:</b> Hourly requests peak at <b>{m['peak_hour']:02d}:00 UTC</b> with <b>{m['peak_requests']:,} requests</b> ({m['peak_pct']:.2f}% of daily volume), compared to the trough at <b>{m['trough_hour']:02d}:00 UTC</b> ({m['trough_requests']:,} requests), showing an almost <b>4x diurnal swing</b>.",
            f"<b>Total Egress Footprint:</b> <b>{m['bw_gib']:.2f} GiB</b> ({m['bw_val']:,.0f} bytes) delivered across 150,000 interactions, averaging <b>{m['avg_kib']:.2f} KiB</b> per request.",
            f"<b>Minimal Failure Rate:</b> Error responses totaled <b>{m['failed_req']:,} requests</b> (<b>{m['failed_pct']:.2f}%</b>), with server-side faults (500/501) occurring only <b>{m['server_err']} times</b> (0.005%).",
        ],
    )


def section_traffic_analysis(datasets: Dict[str, pd.DataFrame], m: Dict[str, Any]) -> None:
    """Section 2: Traffic Analysis - Diurnal patterns and top requested resources."""
    st.subheader("Traffic Analysis")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Peak Traffic Hour</span><span class="kpi-icon">⏰</span></div>
                <div class="kpi-val">{m['peak_hour']:02d}:00 <span style="font-size:1rem; color:{TEXT_SLATE};">UTC</span></div>
                <div class="kpi-footer"><span class="kpi-badge badge-amber">{m['peak_requests']:,} requests</span><span>{m['peak_pct']:.2f}% of daily traffic</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Minimum Traffic Hour</span><span class="kpi-icon">🌙</span></div>
                <div class="kpi-val">{m['trough_hour']:02d}:00 <span style="font-size:1rem; color:{TEXT_SLATE};">UTC</span></div>
                <div class="kpi-footer"><span class="kpi-badge badge-blue">{m['trough_requests']:,} requests</span><span>{m['trough_requests']/m['total_requests']*100:.2f}% of daily traffic</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        avg_hourly = m['total_requests'] / 24
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Average Hourly Requests</span><span class="kpi-icon">📈</span></div>
                <div class="kpi-val">{avg_hourly:,.0f}</div>
                <div class="kpi-footer"><span>Mean throughput over 24 hours</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="chart-title">Hourly Traffic Progression (24-Hour Period)</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-sub">Complete 24-hour traffic progression with peak annotation and daily average baseline</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_hourly_traffic(datasets["hourly"]), use_container_width=True, config={"displayModeBar": False})

    render_observations(
        "Hourly Traffic Insights",
        [
            f"<b>Peak Hour Profile:</b> Traffic peaks at <b>{m['peak_hour']:02d}:00 UTC</b> with <b>{m['peak_requests']:,} requests</b> ({m['peak_pct']:.2f}% of daily volume), corresponding to 11:00 AM Eastern US operational hours.",
            f"<b>Business Hours Concentration:</b> Between 08:00 and 17:00 UTC, the server handled <b>{m['biz_req']:,} requests</b>, representing <b>{m['biz_pct']:.2f}%</b> of total daily volume.",
            f"<b>Off-Peak Maintenance Window:</b> Minimum traffic occurs at <b>{m['trough_hour']:02d}:00 UTC</b> with only <b>{m['trough_requests']:,} requests</b>, indicating the optimal window for batch jobs.",
        ],
    )

    st.markdown('<div class="chart-title">Top 10 Most Frequently Requested Resources</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-sub">Ranked resource distribution showing exact hits per URI endpoint</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_top_pages(datasets["pages"]), use_container_width=True, config={"displayModeBar": False})

    render_observations(
        "Resource Access Insights",
        [
            f"<b>Most Popular Endpoint:</b> <b><code>{m['top_page']}</code></b> leads with <b>{m['top_page_req']:,} hits</b> ({m['top_page_pct']:.2f}% of all requests).",
            f"<b>Top 10 Concentration:</b> The top 10 resources account for <b>{m['top_10_pages_req']:,} requests</b> (<b>{m['top_10_pages_pct']:.2f}%</b> of total traffic).",
            f"<b>Multimedia Asset Dominance:</b> 8 of the top 10 requested items are static image files (GIF icons and mission logos), accounting for <b>{m['img_pct']:.1f}%</b> of top-10 hits.",
            "<b>HTML Landing Pages:</b> Kennedy Space Center portal homepage (<code>/ksc.html</code>) and server root (<code>/</code>) captured <b>3,760</b> and <b>2,822</b> hits respectively.",
        ],
    )


def section_http_status(datasets: Dict[str, pd.DataFrame], m: Dict[str, Any]) -> None:
    """Section 3: HTTP Status Analysis - Status codes, cache hits, and error rates."""
    st.subheader("HTTP Status Analysis")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Success Rate (200)</span><span class="kpi-icon">✓</span></div>
                <div class="kpi-val">{m['succ_pct']:.2f}%</div>
                <div class="kpi-footer"><span class="kpi-badge badge-green">{m['req_200']:,} responses</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Cache Hits (304)</span><span class="kpi-icon">⚡</span></div>
                <div class="kpi-val">{m['cached_pct']:.2f}%</div>
                <div class="kpi-footer"><span class="kpi-badge badge-blue">{m['cached_304']:,} cached</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Client Errors (4xx)</span><span class="kpi-icon">⚠</span></div>
                <div class="kpi-val">{m['client_err']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-amber">{m['client_err']/m['total_requests']*100:.2f}%</span><span>404 Not Found: {m['err_404']:,}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Server Errors (5xx)</span><span class="kpi-icon">🚨</span></div>
                <div class="kpi-val">{m['server_err']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-red">0.005%</span><span>500 Internal: 6 | 501: 1</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown('<div class="chart-title">HTTP Status Code Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Proportional breakdown of all returned HTTP response codes</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_status_donut(datasets["status"]), use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.markdown('<div class="chart-title">Status Summary Table</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Numerical overview of response codes, descriptions, and shares</div>', unsafe_allow_html=True)
        df_status = datasets["status"].copy()
        if not df_status.empty:
            df_status["Description"] = df_status["Status Code"].apply(lambda c: STATUS_DESCRIPTIONS.get(int(c), "Unknown"))
            df_status["Percentage"] = (df_status["Requests"] / m["total_requests"] * 100).map("{:.3f}%".format)
            df_status["Requests (Formatted)"] = df_status["Requests"].map("{:,}".format)
            st.dataframe(df_status[["Status Code", "Description", "Requests (Formatted)", "Percentage"]], use_container_width=True, hide_index=True)

    render_observations(
        "Response Code Diagnostics",
        [
            f"<b>High Delivery Rate:</b> <b>{m['succ_pct']:.2f}%</b> of requests succeeded with <b>HTTP 200 OK</b> ({m['req_200']:,} events).",
            f"<b>Caching Benefit:</b> <b>HTTP 304 Not Modified</b> accounts for <b>{m['cached_304']:,} requests</b> ({m['cached_pct']:.2f}%), verifying that browser caching effectively prevented redundant downloads of large logos.",
            f"<b>Redirect Rate:</b> Temporary redirects (HTTP 302) accounted for <b>3,244 requests</b> (2.16%).",
            f"<b>Resource Absence (404):</b> Missing files generated <b>{m['err_404']:,} 404 Not Found</b> responses (0.56%).",
            f"<b>Exceptional Server Stability:</b> Internal server faults (HTTP 500 & 501) totaled only <b>{m['server_err']} occurrences</b> (0.005%), confirming high Apache daemon reliability.",
        ],
    )


def section_visitor_analysis(datasets: Dict[str, pd.DataFrame], m: Dict[str, Any]) -> None:
    """Section 4: Visitor Analysis - Client host ranking and origin analysis."""
    st.subheader("Visitor Analysis")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Top Client Host</span><span class="kpi-icon">👤</span></div>
                <div class="kpi-val-sm">{m['top_host']}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-cyan">{m['top_host_req']:,} requests</span><span>{m['top_host_pct']:.2f}% of total</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Top 10 Concentration</span><span class="kpi-icon">👥</span></div>
                <div class="kpi-val">{m['top_10_hosts_req']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-blue">{m['top_10_hosts_pct']:.2f}%</span><span>Share of all server calls</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Prodigy & AOL Proxies</span><span class="kpi-icon">🏢</span></div>
                <div class="kpi-val">{m['prodigy_req'] + m['aol_req']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-purple">7 of top 10</span><span>Dial-up ISP gateway nodes</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="chart-title">Top 10 Most Active Client Hosts</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-sub">Ranked client hostnames with the #1 host highlighted in cyan</div>', unsafe_allow_html=True)
    st.plotly_chart(plot_top_visitors(datasets["hosts"]), use_container_width=True, config={"displayModeBar": False})

    render_observations(
        "Client Host Origins",
        [
            f"<b>Top Individual Host:</b> <b><code>{m['top_host']}</code></b> generated <b>{m['top_host_req']:,} requests</b> ({m['top_host_pct']:.2f}% of total).",
            f"<b>Commercial ISP Proxy Architecture:</b> Web access in this historical dataset is strongly concentrated through commercial dial-up ISP proxies. Specifically, <b>Prodigy Internet</b> gateways accounted for <b>{m['prodigy_req']:,} requests</b> in the top 10.",
            f"<b>America Online (AOL) Clusters:</b> 4 of the top 10 hosts originate from AOL proxy clusters (<code>*.proxy.aol.com</code>), contributing <b>{m['aol_req']:,} requests</b>.",
            "<b>NASA Internal & Academic Traffic:</b> Kennedy Space Center local node (<code>edams.ksc.nasa.gov</code>, 533 requests) and corporate visitors like Texas Instruments (<code>news.ti.com</code>, 368 requests) highlight active research and corporate exploration.",
        ],
    )


def section_request_analysis(datasets: Dict[str, pd.DataFrame], m: Dict[str, Any]) -> None:
    """Section 5: Request Analysis - HTTP methods and bandwidth consumption."""
    st.subheader("Request Analysis")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">GET Requests</span><span class="kpi-icon">📥</span></div>
                <div class="kpi-val">{m['get_req']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-cyan">{m['get_pct']:.2f}%</span><span>Resource fetches</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">HEAD Requests</span><span class="kpi-icon">🔍</span></div>
                <div class="kpi-val">{m['head_req']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-blue">{m['head_pct']:.2f}%</span><span>Header validation</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">POST Requests</span><span class="kpi-icon">📤</span></div>
                <div class="kpi-val">{m['post_req']:,}</div>
                <div class="kpi-footer"><span class="kpi-badge badge-amber">{m['post_pct']:.3f}%</span><span>Form submissions</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-header"><span class="kpi-label">Total Bandwidth</span><span class="kpi-icon">💾</span></div>
                <div class="kpi-val">{m['bw_gib']:.2f} <span style="font-size:1rem; color:{TEXT_SLATE};">GiB</span></div>
                <div class="kpi-footer"><span class="kpi-badge badge-green">{m['bw_mib']:,.1f} MiB</span><span>2.81 GB Decimal</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown('<div class="chart-title">HTTP Request Verbs Distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Proportional breakdown of GET, HEAD, and POST methods</div>', unsafe_allow_html=True)
        st.plotly_chart(plot_http_methods(datasets["methods"]), use_container_width=True, config={"displayModeBar": False})

    with col2:
        st.markdown('<div class="chart-title">Bandwidth Scale & Units</div>', unsafe_allow_html=True)
        st.markdown('<div class="chart-sub">Detailed binary and decimal representation of data egress</div>', unsafe_allow_html=True)
        bw_df = pd.DataFrame({
            "Metric / Unit": ["Raw Bytes", "Mebibytes (MiB)", "Gibibytes (GiB)", "Megabytes (MB Decimal)", "Gigabytes (GB Decimal)", "Avg Egress / Request"],
            "Value": [
                f"{m['bw_val']:,.0f} B",
                f"{m['bw_mib']:,.2f} MiB",
                f"{m['bw_gib']:.3f} GiB",
                f"{m['bw_val']/1e6:,.2f} MB",
                f"{m['bw_val']/1e9:.3f} GB",
                f"{m['avg_kib']:.2f} KiB ({m['avg_bytes_per_req']:,.1f} B)",
            ],
            "Calculation Base": ["Base 1", "Binary: 1024^2", "Binary: 1024^3", "Decimal: 1000^2", "Decimal: 1000^3", "Total Bandwidth / 150,000"],
        })
        st.dataframe(bw_df, use_container_width=True, hide_index=True)

    render_observations(
        "Protocol & Bandwidth Insights",
        [
            f"<b>Overwhelming GET Dominance:</b> <b>GET</b> requests account for <b>{m['get_pct']:.2f}%</b> ({m['get_req']:,} requests), reflecting a read-heavy informational public portal.",
            f"<b>HEAD Validation Requests:</b> <b>{m['head_req']:,} HEAD calls</b> ({m['head_pct']:.2f}%) were executed by web spiders and cache proxies checking headers without downloading payloads.",
            f"<b>Minimal POST Interactions:</b> Only <b>{m['post_req']} POST requests</b> (0.007%) occurred, consistent with static web browsing.",
            f"<b>Bandwidth Footprint:</b> Total data egress was <b>{m['bw_val']:,.0f} bytes</b> (<b>{m['bw_mib']:,.2f} MiB</b> / <b>{m['bw_gib']:.3f} GiB</b>), averaging <b>{m['avg_kib']:.2f} KiB</b> per transaction.",
        ],
    )


def section_detailed_results(datasets: Dict[str, pd.DataFrame], bandwidth_val: Optional[float], m: Dict[str, Any]) -> None:
    """Section 6: Detailed Results - Professional tables with CSV download buttons."""
    st.subheader("Detailed Results & Dataset Export")
    st.markdown("Inspect, sort, filter, and download all underlying analytical datasets generated by Hadoop, Spark, and Hive.")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 HTTP Status",
        "⏰ Hourly Traffic",
        "📄 Top Pages",
        "🌐 Top Visitors",
        "🔀 HTTP Methods",
        "💾 Bandwidth Summary",
    ])

    with tab1:
        st.markdown("##### HTTP Status Distribution")
        df_status = datasets["status"].copy()
        if not df_status.empty:
            df_status["Description"] = df_status["Status Code"].apply(lambda c: STATUS_DESCRIPTIONS.get(int(c), "Unknown"))
            df_status["Percentage (%)"] = (df_status["Requests"] / m["total_requests"] * 100).map("{:.3f}%".format)
            df_status["Requests Formatted"] = df_status["Requests"].map("{:,}".format)
            col_l, _ = st.columns([1, 4])
            with col_l:
                st.download_button(
                    "⬇ Download Status CSV",
                    data=df_status.to_csv(index=False).encode("utf-8"),
                    file_name="status_summary.csv",
                    mime="text/csv",
                    key="btn_dl_status",
                    use_container_width=True,
                )
            st.dataframe(df_status, use_container_width=True, hide_index=True)

    with tab2:
        st.markdown("##### Hourly Traffic Distribution (All 24 Hours)")
        df_hourly = datasets["hourly"].copy()
        if not df_hourly.empty:
            df_hourly["Time (UTC)"] = df_hourly["Hour"].apply(lambda h: f"{int(h):02d}:00 - {int(h):02d}:59 UTC")
            df_hourly["Percentage (%)"] = (df_hourly["Requests"] / m["total_requests"] * 100).map("{:.3f}%".format)
            df_hourly["Requests Formatted"] = df_hourly["Requests"].map("{:,}".format)
            col_l, _ = st.columns([1, 4])
            with col_l:
                st.download_button(
                    "⬇ Download Hourly Traffic CSV",
                    data=df_hourly.to_csv(index=False).encode("utf-8"),
                    file_name="hourly_traffic.csv",
                    mime="text/csv",
                    key="btn_dl_hourly",
                    use_container_width=True,
                )
            st.dataframe(df_hourly[["Hour", "Time (UTC)", "Requests", "Requests Formatted", "Percentage (%)"]], use_container_width=True, hide_index=True)

    with tab3:
        st.markdown("##### Top 10 Requested Pages")
        df_pages = datasets["pages"].copy()
        if not df_pages.empty:
            df_pages["Share (%)"] = (df_pages["Requests"] / m["total_requests"] * 100).map("{:.3f}%".format)
            df_pages["Hits Formatted"] = df_pages["Requests"].map("{:,}".format)
            col_l, _ = st.columns([1, 4])
            with col_l:
                st.download_button(
                    "⬇ Download Top Pages CSV",
                    data=df_pages.to_csv(index=False).encode("utf-8"),
                    file_name="top_pages.csv",
                    mime="text/csv",
                    key="btn_dl_pages",
                    use_container_width=True,
                )
            st.dataframe(df_pages, use_container_width=True, hide_index=True)

    with tab4:
        st.markdown("##### Top 10 Active Visitors")
        df_hosts = datasets["hosts"].copy()
        if not df_hosts.empty:
            df_hosts["Share (%)"] = (df_hosts["Requests"] / m["total_requests"] * 100).map("{:.3f}%".format)
            df_hosts["Requests Formatted"] = df_hosts["Requests"].map("{:,}".format)
            col_l, _ = st.columns([1, 4])
            with col_l:
                st.download_button(
                    "⬇ Download Top Hosts CSV",
                    data=df_hosts.to_csv(index=False).encode("utf-8"),
                    file_name="top_hosts.csv",
                    mime="text/csv",
                    key="btn_dl_hosts",
                    use_container_width=True,
                )
            st.dataframe(df_hosts, use_container_width=True, hide_index=True)

    with tab5:
        st.markdown("##### HTTP Request Methods")
        df_methods = datasets["methods"].copy()
        if not df_methods.empty:
            df_methods["Share (%)"] = (df_methods["Requests"] / m["total_requests"] * 100).map("{:.4f}%".format)
            df_methods["Requests Formatted"] = df_methods["Requests"].map("{:,}".format)
            col_l, _ = st.columns([1, 4])
            with col_l:
                st.download_button(
                    "⬇ Download HTTP Methods CSV",
                    data=df_methods.to_csv(index=False).encode("utf-8"),
                    file_name="http_methods.csv",
                    mime="text/csv",
                    key="btn_dl_methods",
                    use_container_width=True,
                )
            st.dataframe(df_methods, use_container_width=True, hide_index=True)

    with tab6:
        st.markdown("##### Bandwidth & Data Volume Summary")
        bw_df = pd.DataFrame([
            {"Metric": "Total Bandwidth (Bytes)", "Value": f"{m['bw_val']:,.0f} bytes", "Unit": "Bytes", "Type": "Integer"},
            {"Metric": "Binary Volume (MiB)", "Value": f"{m['bw_mib']:,.2f} MiB", "Unit": "MiB (1024^2 B)", "Type": "Binary Float"},
            {"Metric": "Binary Volume (GiB)", "Value": f"{m['bw_gib']:.3f} GiB", "Unit": "GiB (1024^3 B)", "Type": "Binary Float"},
            {"Metric": "Decimal Volume (MB)", "Value": f"{m['bw_val']/1e6:,.2f} MB", "Unit": "MB (1000^2 B)", "Type": "SI Decimal"},
            {"Metric": "Decimal Volume (GB)", "Value": f"{m['bw_val']/1e9:.3f} GB", "Unit": "GB (1000^3 B)", "Type": "SI Decimal"},
            {"Metric": "Average Bandwidth per Request", "Value": f"{m['avg_kib']:.2f} KiB", "Unit": "KiB", "Type": "Average"},
            {"Metric": "Total Sample Request Count", "Value": f"{m['total_requests']:,}", "Unit": "Requests", "Type": "Count"},
        ])
        col_l, _ = st.columns([1, 4])
        with col_l:
            st.download_button(
                "⬇ Download Bandwidth CSV",
                data=bw_df.to_csv(index=False).encode("utf-8"),
                file_name="bandwidth_summary.csv",
                mime="text/csv",
                key="btn_dl_bw",
                use_container_width=True,
            )
        st.dataframe(bw_df, use_container_width=True, hide_index=True)


# ==============================================================================
# 7. MAIN FUNCTION & SIDEBAR NAVIGATION
# ==============================================================================

def main() -> None:
    inject_theme_css()

    datasets, bandwidth_val, issues = load_all_data()
    metrics = compute_metrics(datasets, bandwidth_val)

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div style="font-size:1.25rem; font-weight:800; color:#ffffff; line-height:1.2;">🌌 NASA Analytics</div>
                <div style="font-size:0.75rem; color:{ACCENT_CYAN}; font-weight:600; letter-spacing:0.06em; margin-top:2px;">BIG DATA PLATFORM</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Historical Web Log Intelligence System")
        st.markdown("---")

        section = st.radio(
            "Navigation",
            (
                "1. Overview",
                "2. Traffic Analysis",
                "3. HTTP Status Analysis",
                "4. Visitor Analysis",
                "5. Request Analysis",
                "6. Detailed Results",
            ),
            index=0,
        )

        st.markdown("---")
        st.markdown(
            f"""
            <div style="font-size:0.76rem; color:{TEXT_MUTED}; line-height:1.6;">
                <div style="color:{TEXT_SLATE}; font-weight:700; margin-bottom:4px;">DATA PIPELINE ARCHITECTURE</div>
                <div>• Storage: <b style="color:#cbd5e1;">Hadoop HDFS</b></div>
                <div>• Processing: <b style="color:#cbd5e1;">Apache Spark</b></div>
                <div>• Warehouse: <b style="color:#cbd5e1;">Apache Hive</b></div>
                <div>• Logs Evaluated: <b style="color:#cbd5e1;">150,000</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("---")
        if issues:
            with st.expander(f"⚠️ Ingestion Notices ({len(issues)})"):
                for issue in issues:
                    st.caption(f"• {issue}")
        else:
            st.success("✓ All analytical datasets verified")

    render_header()

    if section == "1. Overview":
        section_overview(datasets, metrics)
    elif section == "2. Traffic Analysis":
        section_traffic_analysis(datasets, metrics)
    elif section == "3. HTTP Status Analysis":
        section_http_status(datasets, metrics)
    elif section == "4. Visitor Analysis":
        section_visitor_analysis(datasets, metrics)
    elif section == "5. Request Analysis":
        section_request_analysis(datasets, metrics)
    elif section == "6. Detailed Results":
        section_detailed_results(datasets, bandwidth_val, metrics)

    st.markdown("<hr style='border-color: rgba(77, 141, 255, 0.12); margin: 2.5rem 0 1rem 0;'>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; font-size:0.78rem; color:{TEXT_MUTED}; padding-bottom:1rem;">
            <div>
                <b>NASA Web Server Big Data Analytics</b> · M.Sc. Data Science Project Demonstration
            </div>
            <div>
                Powered by <b>Apache Hadoop</b> | <b>Apache Spark</b> | <b>Apache Hive</b> | <b>Streamlit & Plotly</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
