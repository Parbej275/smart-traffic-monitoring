
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os
from streamlit_autorefresh import st_autorefresh

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Smart Traffic Monitoring",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Refresh dashboard every 2 seconds
st_autorefresh(
    interval=2000,
    key="traffic_dashboard_refresh"
)

# ==========================================
# 2. CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0f172a;
    color: white;
}

[data-testid="stHeader"] {
    background-color: #0f172a;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3, p, label {
    color: white !important;
}

[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #334155;
}

[data-testid="stMetricValue"] {
    color: #38bdf8;
}

[data-testid="stMetricLabel"] {
    color: #cbd5e1;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 3. READ LIVE JSON DATA
# ==========================================

def get_live_data():

    default_data = {
        "total": 0,
        "bicycle": 0,
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0
    }

    if os.path.exists("live_data.json"):

        try:

            with open("live_data.json", "r") as file:

                data = json.load(file)

            for key in default_data:

                default_data[key] = int(
                    data.get(key, 0)
                )

        except (OSError, ValueError, json.JSONDecodeError):

            pass

    return default_data


data = get_live_data()

# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("🚦 TRAFFIC SYSTEM")

st.sidebar.markdown("---")

st.sidebar.subheader("System Information")

st.sidebar.write("Detection Model: YOLOv8s")

st.sidebar.write("Tracking: ByteTrack")

st.sidebar.write("Backend: Python + OpenCV")

st.sidebar.write("Frontend: Streamlit")

st.sidebar.markdown("---")

st.sidebar.success("Dashboard Active")

st.sidebar.caption(
    "Smart Traffic Monitoring System"
)

# ==========================================
# 5. MAIN TITLE
# ==========================================

st.title("🚦 SMART TRAFFIC MONITORING SYSTEM")

st.markdown(
    "### Real-Time Vehicle Detection & Traffic Analytics"
)

st.markdown("---")

# ==========================================
# 6. TOTAL VEHICLE COUNTER
# ==========================================

st.subheader("📊 LIVE TRAFFIC OVERVIEW")

total_col1, total_col2 = st.columns([2, 1])

with total_col1:

    st.metric(
        label="TOTAL VEHICLES DETECTED",
        value=data["total"]
    )

with total_col2:

    st.metric(
        label="VEHICLE CATEGORIES",
        value=5
    )

# ==========================================
# 7. INDIVIDUAL VEHICLE COUNTERS
# ==========================================

st.subheader("🚗 VEHICLE CATEGORY STATISTICS")

col1, col2, col3, col4, col5 = st.columns(5)

vehicle_cards = [
    (col1, "🚲 BICYCLES", "bicycle"),
    (col2, "🚗 CARS", "car"),
    (col3, "🏍️ MOTORCYCLES", "motorcycle"),
    (col4, "🚌 BUSES", "bus"),
    (col5, "🚚 TRUCKS", "truck")
]

for column, label, key in vehicle_cards:

    with column:

        st.metric(
            label=label,
            value=data[key]
        )

st.markdown("---")

# ==========================================
# 8. LIVE CAMERA FEED
# ==========================================

st.subheader("📹 LIVE VEHICLE DETECTION CAMERA")

if os.path.exists("live_frame.jpg"):

    try:

        st.image(
            "live_frame.jpg",
            caption="YOLOv8 Real-Time Vehicle Detection",
            use_container_width=True
        )

    except Exception as error:

        st.error(
            f"Camera display error: {error}"
        )

else:

    st.warning(
        "Camera feed not available. "
        "Please start main.py."
    )

st.markdown("---")

# ==========================================
# 9. VEHICLE DISTRIBUTION DATA
# ==========================================

chart_data = pd.DataFrame({

    "Vehicle": [
        "Bicycle",
        "Car",
        "Motorcycle",
        "Bus",
        "Truck"
    ],

    "Count": [
        data["bicycle"],
        data["car"],
        data["motorcycle"],
        data["bus"],
        data["truck"]
    ]

})

# ==========================================
# 10. BAR CHART
# ==========================================

st.subheader("📈 VEHICLE DISTRIBUTION ANALYSIS")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    bar_chart = px.bar(

        chart_data,

        x="Vehicle",

        y="Count",

        color="Vehicle",

        text="Count",

        title="Vehicles by Category",

        template="plotly_dark"

    )

    bar_chart.update_layout(

        paper_bgcolor="#0f172a",

        plot_bgcolor="#0f172a",

        showlegend=False

    )

    st.plotly_chart(
        bar_chart,
        use_container_width=True
    )

# ==========================================
# 11. PIE CHART
# ==========================================

with chart_col2:

    pie_data = chart_data[
        chart_data["Count"] > 0
    ]

    if not pie_data.empty:

        pie_chart = px.pie(

            pie_data,

            names="Vehicle",

            values="Count",

            title="Vehicle Percentage Distribution",

            template="plotly_dark",

            hole=0.45

        )

        pie_chart.update_layout(

            paper_bgcolor="#0f172a",

            font_color="white"

        )

        st.plotly_chart(
            pie_chart,
            use_container_width=True
        )

    else:

        st.info(
            "Vehicle distribution will appear "
            "when vehicles are detected."
        )

st.markdown("---")

# ==========================================
# 12. CSV TRAFFIC HISTORY
# ==========================================

st.subheader("📁 TRAFFIC SESSION HISTORY")

CSV_FILE = "vehicle_report.csv"

if os.path.exists(CSV_FILE):

    try:

        df = pd.read_csv(CSV_FILE)

        expected_columns = [
            "Date",
            "Time",
            "Total",
            "Bicycle",
            "Car",
            "Motorcycle",
            "Bus",
            "Truck"
        ]

        # Support older CSV files without headers
        if list(df.columns) != expected_columns:

            df = pd.read_csv(
                CSV_FILE,
                header=None
            )

            if len(df.columns) >= 8:

                df = df.iloc[:, :8]

                df.columns = expected_columns

        if list(df.columns) == expected_columns:

            for column in expected_columns[2:]:

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce"
                ).fillna(0).astype(int)

            st.dataframe(
                df.iloc[::-1],
                use_container_width=True,
                hide_index=True
            )

            csv_download = df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(

                label="⬇️ DOWNLOAD TRAFFIC REPORT",

                data=csv_download,

                file_name="vehicle_report.csv",

                mime="text/csv"

            )

        else:

            st.warning(
                "CSV file format is not recognized."
            )

    except Exception as error:

        st.error(
            f"CSV reading error: {error}"
        )

else:

    st.info(
        "No traffic history available yet."
    )

# ==========================================
# 13. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#94a3b8;">

    <h4>SMART TRAFFIC MONITORING SYSTEM</h4>

    Powered by Python | OpenCV | YOLOv8 |
    ByteTrack | Streamlit | Plotly

    <p>Real-Time Vehicle Detection and Analytics</p>

    </div>
    """,
    unsafe_allow_html=True
)
