import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import datetime

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="Traffic Violations Insight System",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling with Google Font and dark slate theme
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main container background */
    .stApp {
        background-color: #0d0e15;
        color: #e2e8f0;
    }
    
    /* Glassmorphism KPI card styling */
    .kpi-container {
        display: flex;
        flex-wrap: wrap;
        gap: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .kpi-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.4) 0%, rgba(15, 23, 42, 0.6) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        flex: 1;
        min-width: 200px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        backdrop-filter: blur(8px);
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    
    .kpi-card:hover {
        transform: translateY(-5px);
        border-color: rgba(139, 92, 246, 0.4);
    }
    
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(to right, #a78bfa, #8b5cf6, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    
    .kpi-label {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        font-weight: 600;
    }
    
    /* Title layout */
    .title-banner {
        background: linear-gradient(to right, #1e1b4b, #311042);
        padding: 2.5rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        border-left: 6px solid #8b5cf6;
        box-shadow: 0 4px 20px rgba(0,0,0,0.45);
    }
    
    .title-banner h1 {
        margin: 0;
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    
    .title-banner p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        color: #c084fc;
        font-weight: 300;
    }
    
    /* Streamlit sidebar override */
    section[data-testid="stSidebar"] {
        background-color: #08070d;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Tabs customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.3);
        padding: 6px;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 600;
        font-size: 1rem;
        border: none;
        transition: background-color 0.2s, color 0.2s;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: rgba(255, 255, 255, 0.05);
        color: #f8fafc;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #8b5cf6 !important;
        color: #ffffff !important;
    }
    
    /* Metric widget background remove */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700;
        color: #8b5cf6;
    }
    
    [data-testid="stMetricLabel"] {
        color: #94a3b8;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Data Loading & Caching
# ---------------------------------------------------------
@st.cache_data(show_spinner="Loading preprocessed dataset (approx. 2 million rows)...")
def load_dataset():
    # Load optimized Snappy parquet file
    df = pd.read_parquet("dataset/Traffic_Violations_Cleaned.parquet")
    return df

try:
    df = load_dataset()
except Exception as e:
    st.error(f"Error loading dataset: {e}. Please ensure you ran 'src/preprocessing.py' first.")
    st.stop()

# ---------------------------------------------------------
# Sidebar Filter Controls
# ---------------------------------------------------------
st.sidebar.markdown("<div style='text-align: center; font-size: 5rem; margin-bottom: 0.5rem; line-height: 1;'>🚦</div>", unsafe_allow_html=True)
st.sidebar.title("Dashboard Controls")
st.sidebar.markdown("Use the filters below to slice and dice the violation records.")

# Date Filter
min_date = df['Date Of Stop'].min().date()
max_date = df['Date Of Stop'].max().date()
default_start = min_date
default_end = max_date

st.sidebar.subheader("📅 Date Range")
selected_dates = st.sidebar.date_input(
    "Select stops date range:",
    value=(default_start, default_end),
    min_value=min_date,
    max_value=max_date
)

# Geographic District Filter
st.sidebar.subheader("📍 Police District")
all_districts = sorted(df['SubAgency'].dropna().unique().tolist())
selected_districts = st.sidebar.multiselect(
    "Filter by sub-agency district:",
    options=all_districts,
    default=[]
)

# Violation Category Filter
st.sidebar.subheader("⚠️ Violation Category")
all_categories = sorted(df['Violation Category'].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Filter by custom categories:",
    options=all_categories,
    default=[]
)

# Demographics Filter
st.sidebar.subheader("👤 Driver Demographics")
all_genders = sorted(df['Gender'].dropna().unique().tolist())
selected_genders = st.sidebar.multiselect(
    "Driver Gender:",
    options=all_genders,
    default=[]
)

all_races = sorted(df['Race'].dropna().unique().tolist())
selected_races = st.sidebar.multiselect(
    "Driver Race:",
    options=all_races,
    default=[]
)

# Enforcement Type / Outcome Filter
st.sidebar.subheader("👮 Enforcement & Outcomes")
all_violation_types = sorted(df['Violation Type'].dropna().unique().tolist())
selected_violation_types = st.sidebar.multiselect(
    "Outcome (Citation/Warning):",
    options=all_violation_types,
    default=[]
)

# Filter trigger
accidents_only = st.sidebar.checkbox("Accidents involved only", value=False)
dui_only = st.sidebar.checkbox("DUI/Alcohol stops only", value=False)

# ---------------------------------------------------------
# Apply Filters to Dataframe (with performance checks)
# ---------------------------------------------------------
filtered_df = df.copy()

# Apply Date Filter
if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_dt = pd.to_datetime(selected_dates[0])
    end_dt = pd.to_datetime(selected_dates[1])
    filtered_df = filtered_df[(filtered_df['Date Of Stop'] >= start_dt) & (filtered_df['Date Of Stop'] <= end_dt)]

# Apply Multi-select Filters
if selected_districts:
    filtered_df = filtered_df[filtered_df['SubAgency'].isin(selected_districts)]
if selected_categories:
    filtered_df = filtered_df[filtered_df['Violation Category'].isin(selected_categories)]
if selected_genders:
    filtered_df = filtered_df[filtered_df['Gender'].isin(selected_genders)]
if selected_races:
    filtered_df = filtered_df[filtered_df['Race'].isin(selected_races)]
if selected_violation_types:
    filtered_df = filtered_df[filtered_df['Violation Type'].isin(selected_violation_types)]

# Apply checkboxes
if accidents_only:
    filtered_df = filtered_df[filtered_df['Accident'] == True]
if dui_only:
    filtered_df = filtered_df[filtered_df['Alcohol'] == True]

# ---------------------------------------------------------
# Main Page Render
# ---------------------------------------------------------
st.markdown("""
    <div class="title-banner">
        <h1>Traffic Violations Insight System</h1>
        <p>A Data Analytics & Visualization Dashboard for Montgomery County Traffic Stops</p>
    </div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header KPIs Section (Glassmorphic Cards)
# ---------------------------------------------------------
total_records = len(filtered_df)
total_stops = len(filtered_df['SeqID'].unique()) if total_records > 0 else 0

if total_stops > 0:
    citation_count = len(filtered_df[filtered_df['Violation Type'] == 'CITATION'])
    citation_rate = (citation_count / total_records) * 100
    accident_stops = len(filtered_df[filtered_df['Accident'] == True])
    accident_rate = (accident_stops / total_stops) * 100
    search_stops = len(filtered_df[filtered_df['Search Conducted'] == True])
    search_rate = (search_stops / total_stops) * 100
    dui_stops = len(filtered_df[filtered_df['Alcohol'] == True])
else:
    citation_rate = 0.0
    accident_rate = 0.0
    search_rate = 0.0
    dui_stops = 0

kpi_html = f"""
    <div class="kpi-container">
        <div class="kpi-card">
            <div class="kpi-value">{total_stops:,}</div>
            <div class="kpi-label">Unique Stops</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{total_records:,}</div>
            <div class="kpi-label">Total Violations Charged</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{citation_rate:.1f}%</div>
            <div class="kpi-label">Citation Rate</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{accident_stops:,} ({accident_rate:.2f}%)</div>
            <div class="kpi-label">Accidents Involved</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-value">{dui_stops:,}</div>
            <div class="kpi-label">DUI / Alcohol Stops</div>
        </div>
    </div>
"""
st.markdown(kpi_html, unsafe_allow_html=True)

# Create layout tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Executive Summary", 
    "🚦 Violation Analysis", 
    "👤 Demographic Trends", 
    "📍 Hotspot Map", 
    "🔍 Data Explorer"
])

# Plotly theme details
PLOTLY_DARK_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#e2e8f0', family='Outfit, sans-serif'),
    xaxis=dict(gridcolor='#1e293b', zeroline=False),
    yaxis=dict(gridcolor='#1e293b', zeroline=False),
    legend=dict(bgcolor='rgba(0,0,0,0)'),
    margin=dict(t=50, b=40, l=40, r=20)
)

# ---------------------------------------------------------
# Tab 1: Executive Summary
# ---------------------------------------------------------
with tab1:
    if total_records == 0:
        st.warning("No records match the current filters. Adjust your filters on the left.")
    else:
        st.subheader("Traffic Stop Volume and Timing Analysis")
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Monthly Stop Trend line chart
            # To preserve memory and render instantly, aggregate by stop month/year
            df_trend = filtered_df.groupby(['Stop Year', 'Stop Month']).size().reset_index(name='Stops')
            # Create a string month-year column for ordering
            months_order = ['January', 'February', 'March', 'April', 'May', 'June', 
                            'July', 'August', 'September', 'October', 'November', 'December']
            df_trend['Stop Month'] = pd.Categorical(df_trend['Stop Month'], categories=months_order, ordered=True)
            df_trend = df_trend.sort_values(['Stop Year', 'Stop Month'])
            df_trend['Date_Str'] = df_trend['Stop Month'].astype(str) + " " + df_trend['Stop Year'].astype(str)
            
            fig_trend = px.line(
                df_trend, 
                x='Date_Str', 
                y='Stops',
                title="Stops Trend Over Time (Monthly)",
                color_discrete_sequence=['#8b5cf6'],
                markers=True
            )
            fig_trend.update_layout(PLOTLY_DARK_LAYOUT)
            fig_trend.update_xaxes(tickangle=45)
            st.plotly_chart(fig_trend, use_container_width=True)
            
        with col2:
            # Timing Analysis: Stops by Day of Week
            days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            df_days = filtered_df.groupby('Stop Day of Week', observed=False).size().reset_index(name='Stops')
            df_days['Stop Day of Week'] = pd.Categorical(df_days['Stop Day of Week'], categories=days_order, ordered=True)
            df_days = df_days.sort_values('Stop Day of Week')
            
            fig_days = px.bar(
                df_days, 
                x='Stop Day of Week', 
                y='Stops',
                title="Stops by Day of Week",
                color='Stops',
                color_continuous_scale=px.colors.sequential.Purples
            )
            fig_days.update_layout(PLOTLY_DARK_LAYOUT)
            fig_days.update_coloraxes(showscale=False)
            st.plotly_chart(fig_days, use_container_width=True)
            
        st.markdown("---")
        
        # Bottom row timing analysis: Stops by Hour Heatmap
        st.subheader("Busiest Hours of the Day")
        col3, col4 = st.columns([2, 1])
        
        with col3:
            # Heatmap of Day vs. Hour
            df_heat = filtered_df.groupby(['Stop Day of Week', 'Stop Hour'], observed=False).size().reset_index(name='Stops')
            df_heat['Stop Day of Week'] = pd.Categorical(df_heat['Stop Day of Week'], categories=days_order, ordered=True)
            # Pivot
            df_pivot = df_heat.pivot(index='Stop Day of Week', columns='Stop Hour', values='Stops').fillna(0)
            
            fig_heat = px.imshow(
                df_pivot,
                labels=dict(x="Hour of Day", y="Day of Week", color="Total Stops"),
                x=list(range(24)),
                y=days_order,
                color_continuous_scale=px.colors.sequential.Sunsetdark,
                title="Traffic Stops Activity Matrix (Day of Week vs. Hour)"
            )
            fig_heat.update_layout(PLOTLY_DARK_LAYOUT)
            st.plotly_chart(fig_heat, use_container_width=True)
            
        with col4:
            # Stop Hour Distribution
            df_hour = filtered_df.groupby('Stop Hour').size().reset_index(name='Stops')
            fig_hour = px.bar(
                df_hour,
                x='Stop Hour',
                y='Stops',
                title="Violation Volume by Hour",
                color='Stops',
                color_continuous_scale=px.colors.sequential.Teal
            )
            fig_hour.update_layout(PLOTLY_DARK_LAYOUT)
            fig_hour.update_coloraxes(showscale=False)
            st.plotly_chart(fig_hour, use_container_width=True)

# ---------------------------------------------------------
# Tab 2: Violation Analysis
# ---------------------------------------------------------
with tab2:
    if total_records == 0:
        st.warning("No records match the current filters. Adjust your filters on the left.")
    else:
        st.subheader("Violation Types and Vehicle Metrics")
        
        col1, col2 = st.columns(2)
        with col1:
            # Violation Categories Bar Chart
            df_cat = filtered_df.groupby('Violation Category', observed=False).size().reset_index(name='Count')
            df_cat = df_cat.sort_values('Count', ascending=True)
            
            fig_cat = px.bar(
                df_cat,
                y='Violation Category',
                x='Count',
                orientation='h',
                title="Stops by Engineered Violation Category",
                color='Count',
                color_continuous_scale=px.colors.sequential.Agsunset
            )
            fig_cat.update_layout(PLOTLY_DARK_LAYOUT)
            fig_cat.update_coloraxes(showscale=False)
            st.plotly_chart(fig_cat, use_container_width=True)
            
        with col2:
            # Top cited vehicle makes
            df_make = filtered_df.groupby('Make', observed=False).size().reset_index(name='Count')
            df_make = df_make.sort_values('Count', ascending=False).head(10)
            
            fig_make = px.bar(
                df_make,
                x='Make',
                y='Count',
                title="Top 10 Cited Vehicle Makes",
                color='Count',
                color_continuous_scale=px.colors.sequential.Magenta
            )
            fig_make.update_layout(PLOTLY_DARK_LAYOUT)
            fig_make.update_coloraxes(showscale=False)
            st.plotly_chart(fig_make, use_container_width=True)
            
        st.markdown("---")
        
        # Specific Charges Table and Make Year distribution
        col3, col4 = st.columns([1, 1])
        
        with col3:
            st.write("#### Most Frequent Violation Charges (Top 10)")
            df_charge = filtered_df.groupby(['Charge', 'Description'], observed=False).size().reset_index(name='Incidents')
            df_charge = df_charge.sort_values('Incidents', ascending=False).head(10)
            st.dataframe(
                df_charge.rename(columns={'Charge': 'Code', 'Description': 'Legal Description', 'Incidents': 'Count'}),
                hide_index=True,
                use_container_width=True
            )
            
        with col4:
            # Vehicle Year distribution
            df_year = filtered_df.groupby('Year', observed=False).size().reset_index(name='Count')
            # Remove any float years converted back or NaN
            df_year = df_year.dropna()
            
            fig_year = px.line(
                df_year,
                x='Year',
                y='Count',
                title="Distribution of Cited Vehicle Manufacture Years",
                color_discrete_sequence=['#f59e0b']
            )
            fig_year.update_layout(PLOTLY_DARK_LAYOUT)
            st.plotly_chart(fig_year, use_container_width=True)

# ---------------------------------------------------------
# Tab 3: Demographic Trends
# ---------------------------------------------------------
with tab3:
    if total_records == 0:
        st.warning("No records match the current filters. Adjust your filters on the left.")
    else:
        st.subheader("Demographics Analysis & Correlation")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Gender Breakdown of Stops
            df_gender_stops = filtered_df.groupby('Gender', observed=False).size().reset_index(name='Count')
            fig_gender = px.pie(
                df_gender_stops,
                values='Count',
                names='Gender',
                title="Stops by Driver Gender",
                color_discrete_sequence=['#3b82f6', '#ec4899', '#94a3b8'],
                hole=0.4
            )
            fig_gender.update_layout(PLOTLY_DARK_LAYOUT)
            st.plotly_chart(fig_gender, use_container_width=True)
            
        with col2:
            # Race Breakdown of Stops
            df_race_stops = filtered_df.groupby('Race', observed=False).size().reset_index(name='Count')
            df_race_stops = df_race_stops.sort_values('Count', ascending=False)
            fig_race = px.bar(
                df_race_stops,
                x='Race',
                y='Count',
                title="Stops by Driver Race",
                color='Count',
                color_continuous_scale=px.colors.sequential.Blues
            )
            fig_race.update_layout(PLOTLY_DARK_LAYOUT)
            fig_race.update_coloraxes(showscale=False)
            st.plotly_chart(fig_race, use_container_width=True)
            
        st.markdown("---")
        
        st.subheader("Outcome Rates by Demographics")
        col3, col4 = st.columns(2)
        
        with col3:
            # Citation Rate vs Warning Rate by Race
            # Group by Race and Outcome Type
            df_race_out = filtered_df.groupby(['Race', 'Violation Type'], observed=False).size().reset_index(name='Count')
            # Pivot to compute citation rate
            df_race_pivot = df_race_out.pivot(index='Race', columns='Violation Type', values='Count').fillna(0)
            if 'CITATION' in df_race_pivot.columns and 'WARNING' in df_race_pivot.columns:
                df_race_pivot['Total'] = df_race_pivot.sum(axis=1)
                df_race_pivot['Citation %'] = (df_race_pivot['CITATION'] / df_race_pivot['Total']) * 100
                df_race_pivot['Warning %'] = (df_race_pivot['WARNING'] / df_race_pivot['Total']) * 100
                df_race_pivot = df_race_pivot.reset_index()
                
                fig_race_out = go.Figure()
                fig_race_out.add_trace(go.Bar(
                    name='Citation %', 
                    x=df_race_pivot['Race'], 
                    y=df_race_pivot['Citation %'],
                    marker_color='#ef4444'
                ))
                fig_race_out.add_trace(go.Bar(
                    name='Warning %', 
                    x=df_race_pivot['Race'], 
                    y=df_race_pivot['Warning %'],
                    marker_color='#10b981'
                ))
                fig_race_out.update_layout(
                    title="Outcome Rates by Race (Citation vs Warning %)",
                    barmode='stack',
                    **PLOTLY_DARK_LAYOUT
                )
                st.plotly_chart(fig_race_out, use_container_width=True)
            else:
                st.info("Insufficient citation/warning classification details in selected data subset.")
                
        with col4:
            # Search Conducted Rate by Race
            df_race_search = filtered_df.groupby(['Race', 'Search Conducted'], observed=False).size().reset_index(name='Count')
            df_race_search_pivot = df_race_search.pivot(index='Race', columns='Search Conducted', values='Count').fillna(0)
            if True in df_race_search_pivot.columns:
                df_race_search_pivot['Total'] = df_race_search_pivot.sum(axis=1)
                df_race_search_pivot['Search Rate %'] = (df_race_search_pivot[True] / df_race_search_pivot['Total']) * 100
                df_race_search_pivot = df_race_search_pivot.reset_index()
                
                fig_search_race = px.bar(
                    df_race_search_pivot,
                    x='Race',
                    y='Search Rate %',
                    title="Search Conducted Rate (%) by Driver Race",
                    color='Search Rate %',
                    color_continuous_scale=px.colors.sequential.Electric
                )
                fig_search_race.update_layout(PLOTLY_DARK_LAYOUT)
                fig_search_race.update_coloraxes(showscale=False)
                st.plotly_chart(fig_search_race, use_container_width=True)
            else:
                st.info("No search outcomes recorded in current filtered subset.")

# ---------------------------------------------------------
# Tab 4: Hotspot Map (Aggregated coordinates for speed)
# ---------------------------------------------------------
with tab4:
    st.subheader("Geographical Density of Violations")
    
    # Filter only rows with valid coordinates
    map_df = filtered_df[['Latitude', 'Longitude']].dropna()
    map_df = map_df[(map_df['Latitude'] != 0) & (map_df['Longitude'] != 0)]
    
    if len(map_df) == 0:
        st.warning("No geographic coordinate records match current filters.")
    else:
        st.markdown(f"Displaying **{len(map_df):,}** geographic points aggregated into clusters.")
        
        # Round latitude/longitude to 3 decimal places (~100 meters) and aggregate
        map_df['lat_round'] = map_df['Latitude'].round(3)
        map_df['lon_round'] = map_df['Longitude'].round(3)
        hotspots = map_df.groupby(['lat_round', 'lon_round']).size().reset_index(name='Violations')
        
        # Explicitly convert to native python float types to prevent pydeck serialization bugs
        hotspots['lat_round'] = hotspots['lat_round'].astype(float)
        hotspots['lon_round'] = hotspots['lon_round'].astype(float)
        
        # Normalize weights for representation
        max_violations = hotspots['Violations'].max()
        hotspots['radius'] = ((hotspots['Violations'] / max_violations * 40) + 5).astype(float)
        
        # Define colors in Python to prevent JS parser errors in deck.gl
        hotspots['color'] = hotspots['Violations'].apply(
            lambda x: [139, 92, 246, 150] if x < 10 else [239, 68, 68, 200]
        )
        
        # Center coordinate calculation using native float
        center_lat = float(hotspots['lat_round'].median())
        center_lon = float(hotspots['lon_round'].median())
        
        # Pydeck visual layer
        layer = pdk.Layer(
            "ScatterplotLayer",
            hotspots,
            pickable=True,
            opacity=0.7,
            stroked=True,
            filled=True,
            radius_scale=6,
            radius_min_pixels=2,
            radius_max_pixels=30,
            line_width_min_pixels=1,
            get_position="[lon_round, lat_round]",
            get_radius="radius",
            get_fill_color="color",
            get_line_color=[255, 255, 255],
        )
        
        view_state = pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=11,
            pitch=30
        )
        
        r = pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "Violations: {Violations}\nLocation: ({lat_round}, {lon_round})"},
            map_style="dark"
        )
        st.pydeck_chart(r)
        st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 0.85rem;'>Note: Red indicators represent highly active enforcement zones (>10 violations cluster), purple represents minor clusters.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Tab 5: Data Explorer
# ---------------------------------------------------------
with tab5:
    st.subheader("Browse Raw Records")
    st.markdown("Displaying a paginated preview of filtered records.")
    
    # We display a selection of interesting columns
    display_cols = [
        'SeqID', 'Date Of Stop', 'Time Of Stop', 'SubAgency', 'Description', 
        'Violation Category', 'Violation Type', 'Charge', 'Make', 'Model', 
        'Year', 'Color', 'Race', 'Gender', 'Accident'
    ]
    
    # Render interactive DataFrame
    st.dataframe(
        filtered_df[display_cols].head(500),
        use_container_width=True,
        hide_index=True
    )
    
    st.markdown(f"*Showing top 500 rows out of {len(filtered_df):,} matching violations.*")
    
    # Download filtered dataset button
    @st.cache_data
    def convert_df_to_csv(df_to_convert):
        # We sample or cap export to 50k rows to avoid browser crash/network overload
        export_limit = 50000
        return df_to_convert.head(export_limit).to_csv(index=False).encode('utf-8')
    
    if len(filtered_df) > 0:
        csv_data = convert_df_to_csv(filtered_df[display_cols])
        st.download_button(
            label="Download Filtered Data as CSV (Capped at 50,000 rows)",
            data=csv_data,
            file_name="filtered_traffic_violations.csv",
            mime="text/csv"
        )
