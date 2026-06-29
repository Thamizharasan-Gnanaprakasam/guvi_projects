import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Page configuration
st.set_page_config(
    page_title="Rapido Intelligent Mobility Insights",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (CSS)
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
        color: #fafafa;
    }
    .stMetric {
        background-color: #1e293b;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #334155;
    }
    .stButton>button {
        background-color: #fbbf24;
        color: #1e293b;
        font-weight: bold;
        border-radius: 5px;
        border: none;
    }
    .stButton>button:hover {
        background-color: #f59e0b;
        color: #1e293b;
    }
    h1, h2, h3 {
        color: #fbbf24;
    }
</style>
""", unsafe_allow_html=True)

# API Base URL
API_URL = "http://localhost:8000"

# Title
st.title("🚕 Rapido: Intelligent Mobility Insights & Predictions")
st.subheader("Ride Patterns, Cancellation Risk Analysis, and Fare Forecasting Decision System")

# Load Cleaned Datasets for Visualizations
DATA_DIR = 'datasets_clean'
@st.cache_data
def load_clean_data():
    try:
        bookings = pd.read_csv(os.path.join(DATA_DIR, 'bookings_clean.csv'))
        customers = pd.read_csv(os.path.join(DATA_DIR, 'customers_clean.csv'))
        drivers = pd.read_csv(os.path.join(DATA_DIR, 'drivers_clean.csv'))
        return bookings, customers, drivers
    except Exception as e:
        st.error(f"Error loading data: {e}. Make sure step 1 data cleaning has run successfully.")
        return None, None, None

bookings, customers, drivers = load_clean_data()

# Navigation Tabs
tab_insights, tab_outcome, tab_risk = st.tabs([
    "📈 Business Insights & EDA",
    "🔮 Ride Outcome & Fare Estimator",
    "⚠️ Customer & Driver Risk Profiler"
])

# ----------------- TAB 1: BUSINESS INSIGHTS & EDA -----------------
with tab_insights:
    if bookings is not None:
        st.header("Exploratory Data Analysis Dashboard")
        
        # Sidebar-like filters in top row
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            selected_city = st.selectbox("Select City for Analytics", ["All"] + list(bookings['city'].unique()))
        with col_f2:
            selected_vehicle = st.selectbox("Select Vehicle Type for Analytics", ["All"] + list(bookings['vehicle_type'].unique()))
            
        # Filter Data
        filtered_bookings = bookings.copy()
        if selected_city != "All":
            filtered_bookings = filtered_bookings[filtered_bookings['city'] == selected_city]
        if selected_vehicle != "All":
            filtered_bookings = filtered_bookings[filtered_bookings['vehicle_type'] == selected_vehicle]
            
        # Metrics Cards
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        total_rides = len(filtered_bookings)
        completed_rides = len(filtered_bookings[filtered_bookings['booking_status'] == 'Completed'])
        cancelled_rides = len(filtered_bookings[filtered_bookings['booking_status'] == 'Cancelled'])
        cancellation_rate = (cancelled_rides / total_rides * 100) if total_rides > 0 else 0.0
        avg_fare = filtered_bookings['booking_value'].mean() if total_rides > 0 else 0.0
        
        with m_col1:
            st.metric("Total Bookings", f"{total_rides:,}")
        with m_col2:
            st.metric("Completed Rides", f"{completed_rides:,}")
        with m_col3:
            st.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")
        with m_col4:
            st.metric("Average Booking Value", f"₹{avg_fare:.2f}")
            
        # Row 1: Charts
        col_c1, col_c2 = st.columns(2)
        
        with col_c1:
            st.subheader("Ride Volumes by Hour & Status")
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.countplot(
                data=filtered_bookings, 
                x='hour_of_day', 
                hue='booking_status', 
                ax=ax,
                palette={'Completed': '#10b981', 'Cancelled': '#ef4444', 'Incomplete': '#3b82f6'}
            )
            ax.set_title("Hourly Ride Pattern")
            ax.set_xlabel("Hour of Day")
            ax.set_ylabel("Bookings Count")
            st.pyplot(fig)
            
        with col_c2:
            st.subheader("Cancellation Heatmap by City")
            fig, ax = plt.subplots(figsize=(10, 5))
            city_pivot = pd.crosstab(bookings['city'], bookings['booking_status'], normalize='index') * 100
            sns.heatmap(city_pivot, annot=True, cmap="YlOrRd", fmt=".2f", ax=ax)
            ax.set_title("Booking Outcome Percentages across Cities")
            st.pyplot(fig)
            
        # Row 2: Charts
        col_c3, col_c4 = st.columns(2)
        
        with col_c3:
            st.subheader("Traffic & Weather vs Cancellations")
            cancellation_by_traffic = filtered_bookings.groupby('traffic_level')['booking_status'].apply(lambda x: (x == 'Cancelled').mean() * 100).reset_index()
            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(data=cancellation_by_traffic, x='traffic_level', y='booking_status', ax=ax, palette='viridis')
            ax.set_title("Cancellation Rate (%) by Traffic Level")
            ax.set_ylabel("Cancellation Rate (%)")
            ax.set_xlabel("Traffic Level")
            st.pyplot(fig)
            
        with col_c4:
            st.subheader("Payment Method Usage Patterns")
            fig, ax = plt.subplots(figsize=(7, 7))
            payment_counts = filtered_bookings['payment_method'].value_counts()
            ax.pie(payment_counts, labels=payment_counts.index, autopct='%1.1f%%', colors=sns.color_palette("pastel"))
            ax.set_title("Share of Payment Methods Used")
            st.pyplot(fig)

# ----------------- TAB 2: RIDE OUTCOME & FARE ESTIMATOR -----------------
with tab_outcome:
    st.header("Predict Ride Outcome & Dynamic Fare")
    st.write("This tool queries the FastAPI prediction API to predict the expected outcome of a booking and dynamic fare details.")
    
    # Check if API is running
    api_online = False
    try:
        res = requests.get(f"{API_URL}/health", timeout=2)
        if res.status_code == 200:
            api_online = True
    except Exception:
        pass
        
    if not api_online:
        st.warning("⚠️ The FastAPI prediction API is currently OFFLINE. Please start it using the instructions in the README. Predictions will not work until the API is online.")
        
    # Get values from API for dropdowns (locations, cities, etc.)
    cities = ["Bangalore", "Mumbai", "Chennai", "Delhi", "Hyderabad"]
    locations = [f"Loc_{i}" for i in range(1, 51)]
    cust_ids = []
    drv_ids = []
    
    if api_online:
        try:
            locs_resp = requests.get(f"{API_URL}/api/locations").json()
            cities = locs_resp.get("cities", cities)
            locations = locs_resp.get("pickup_locations", locations)
            cust_ids = requests.get(f"{API_URL}/api/customers").json()
            drv_ids = requests.get(f"{API_URL}/api/drivers").json()
        except Exception as e:
            st.error(f"Error communicating with API helpers: {e}")
            
    col_input1, col_input2 = st.columns(2)
    
    with col_input1:
        st.subheader("Ride Information")
        city = st.selectbox("City", cities)
        pickup_location = st.selectbox("Pickup Location", locations, index=0)
        drop_location = st.selectbox("Drop Location", locations, index=1)
        vehicle_type = st.selectbox("Vehicle Type", ["Bike", "Auto", "Cab"])
        ride_distance = st.slider("Ride Distance (km)", min_value=1.0, max_value=25.0, value=7.5, step=0.1)
        estimated_time = st.slider("Estimated Ride Time (minutes)", min_value=3.0, max_value=120.0, value=25.0, step=1.0)
        hour_of_day = st.slider("Hour of Day", min_value=0, max_value=23, value=12)
        
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            traffic_level = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
        with col_t2:
            weather_condition = st.selectbox("Weather Condition", ["Clear", "Rain", "Heavy Rain"])
            
        base_fare = st.number_input("Base Fare (₹)", min_value=10.0, value=75.0, step=1.0)
        surge_multiplier = st.slider("Surge Multiplier", min_value=1.0, max_value=3.0, value=1.0, step=0.1)

    with col_input2:
        st.subheader("Customer & Driver Profiles Selection")
        
        # Load profile option
        load_profile = st.checkbox("Auto-populate customer/driver from Database Profile", value=True)
        
        customer_gender = "Male"
        customer_age = 30.0
        cancellation_rate = 0.1
        avg_customer_rating = 4.5
        loyalty_score = 0.5
        
        driver_age = 35.0
        driver_exp = 5.0
        acceptance_rate = 0.8
        delay_rate = 0.05
        avg_driver_rating = 4.4
        reliability_score = 0.7
        
        if load_profile and api_online:
            sel_cust = st.selectbox("Select Customer ID", cust_ids[:20] if cust_ids else ["C_000001"])
            sel_drv = st.selectbox("Select Driver ID", drv_ids[:20] if drv_ids else ["D_000001"])
            
            # Fetch profile
            try:
                c_prof = requests.get(f"{API_URL}/api/customer/{sel_cust}").json()
                d_prof = requests.get(f"{API_URL}/api/driver/{sel_drv}").json()
                
                # Show customer summary card
                st.info(f"👤 **Customer Profile ({sel_cust}):** {c_prof['customer_gender']}, Age {c_prof['customer_age']} | Rating: {c_prof['avg_customer_rating']} ⭐ | Loyalty: {c_prof['Customer_Loyalty_Score']:.2f}")
                # Show driver summary card
                st.success(f"🚖 **Driver Profile ({sel_drv}):** Age {d_prof['driver_age']}, Exp: {d_prof['driver_experience_years']} yrs | Rating: {d_prof['avg_driver_rating']} ⭐ | Reliability: {d_prof['Driver_Reliability_Score']:.2f}")
                
                customer_gender = c_prof['customer_gender']
                customer_age = c_prof['customer_age']
                cancellation_rate = c_prof['cancellation_rate']
                avg_customer_rating = c_prof['avg_customer_rating']
                loyalty_score = c_prof['Customer_Loyalty_Score']
                
                driver_age = d_prof['driver_age']
                driver_exp = d_prof['driver_experience_years']
                acceptance_rate = d_prof['acceptance_rate']
                delay_rate = d_prof['delay_rate']
                avg_driver_rating = d_prof['avg_driver_rating']
                reliability_score = d_prof['Driver_Reliability_Score']
                
            except Exception as e:
                st.error(f"Error fetching profile details: {e}")
        else:
            # Custom input if disabled
            st.markdown("##### Customer Manual Inputs")
            col_cm1, col_cm2 = st.columns(2)
            with col_cm1:
                customer_gender = st.selectbox("Customer Gender", ["Male", "Female", "Non-Binary"])
                customer_age = st.number_input("Customer Age", min_value=18, max_value=80, value=30)
            with col_cm2:
                cancellation_rate = st.slider("Customer Cancellation Rate", 0.0, 1.0, 0.1)
                avg_customer_rating = st.slider("Avg Customer Rating", 1.0, 5.0, 4.5)
                loyalty_score = st.slider("Customer Loyalty Score", 0.0, 1.0, 0.5)
                
            st.markdown("##### Driver Manual Inputs")
            col_dm1, col_dm2 = st.columns(2)
            with col_dm1:
                driver_age = st.number_input("Driver Age", min_value=18, max_value=70, value=35)
                driver_exp = st.slider("Driver Experience (Years)", 0.0, 40.0, 5.0)
            with col_dm2:
                acceptance_rate = st.slider("Driver Acceptance Rate", 0.0, 1.0, 0.8)
                delay_rate = st.slider("Driver Delay Rate", 0.0, 1.0, 0.05)
                avg_driver_rating = st.slider("Avg Driver Rating", 1.0, 5.0, 4.4)
                reliability_score = st.slider("Driver Reliability Score", 0.0, 1.0, 0.7)

    st.markdown("---")
    
    # Predict button
    if st.button("Calculate Estimated Fare & Predict Ride Outcome"):
        if api_online:
            # Call Fare Estimation API
            fare_payload = {
                "ride_distance_km": ride_distance,
                "traffic_level": traffic_level,
                "weather_condition": weather_condition,
                "hour_of_day": hour_of_day,
                "vehicle_type": vehicle_type,
                "surge_multiplier": surge_multiplier,
                "estimated_ride_time_min": estimated_time
            }
            
            # Call Ride Outcome API
            outcome_payload = {
                "city": city,
                "vehicle_type": vehicle_type,
                "ride_distance_km": ride_distance,
                "estimated_ride_time_min": estimated_time,
                "traffic_level": traffic_level,
                "weather_condition": weather_condition,
                "base_fare": base_fare,
                "surge_multiplier": surge_multiplier,
                "hour_of_day": hour_of_day,
                "pickup_location": pickup_location,
                "drop_location": drop_location,
                "customer_gender": customer_gender,
                "customer_age": customer_age,
                "Customer_Loyalty_Score": loyalty_score,
                "avg_customer_rating": avg_customer_rating,
                "cancellation_rate": cancellation_rate,
                "driver_age": driver_age,
                "driver_experience_years": driver_exp,
                "Driver_Reliability_Score": reliability_score,
                "avg_driver_rating": avg_driver_rating,
                "acceptance_rate": acceptance_rate,
                "delay_rate": delay_rate
            }
            
            with st.spinner("Calling ML Models via FastAPI..."):
                try:
                    fare_resp = requests.post(f"{API_URL}/predict/fare", json=fare_payload).json()
                    outcome_resp = requests.post(f"{API_URL}/predict/ride_outcome", json=outcome_payload).json()
                    
                    # Layout outputs
                    col_out1, col_out2 = st.columns(2)
                    with col_out1:
                        st.success("### 💰 Fare Forecasting Results")
                        st.metric("Estimated Booking Value", f"₹{fare_resp['predicted_fare']:.2f}")
                        st.write(f"- **Fare per KM:** ₹{fare_resp['fare_per_km']:.2f}")
                        st.write(f"- **Fare per Minute:** ₹{fare_resp['fare_per_min']:.2f}")
                        
                    with col_out2:
                        outcome = outcome_resp['prediction']
                        probs = outcome_resp['probabilities']
                        
                        if outcome == 'Completed':
                            st.success(f"### 🎯 Forecasted Outcome: **{outcome}**")
                        elif outcome == 'Cancelled':
                            st.error(f"### 🎯 Forecasted Outcome: **{outcome}**")
                        else:
                            st.warning(f"### 🎯 Forecasted Outcome: **{outcome}**")
                            
                        # Show probabilities as progress bars
                        st.write("##### Probability Distribution:")
                        st.write("Completed")
                        st.progress(probs['Completed'])
                        st.caption(f"{probs['Completed'] * 100:.2f}%")
                        
                        st.write("Cancelled")
                        st.progress(probs['Cancelled'])
                        st.caption(f"{probs['Cancelled'] * 100:.2f}%")
                        
                        st.write("Incomplete")
                        st.progress(probs['Incomplete'])
                        st.caption(f"{probs['Incomplete'] * 100:.2f}%")
                        
                except Exception as e:
                    st.error(f"An error occurred during prediction API call: {e}")
        else:
            st.error("Cannot perform prediction. FastAPI prediction API is offline.")

# ----------------- TAB 3: CUSTOMER & DRIVER RISK PROFILER -----------------
with tab_risk:
    st.header("Operations Risk Profiling")
    st.write("Assess risk profiles of customers (Cancellation risk) and drivers (Delay/Incompletion risk) using historical behavioral dynamics.")
    
    col_r1, col_r2 = st.columns(2)
    
    with col_r1:
        st.subheader("Customer Cancellation Risk Profiler")
        if api_online and cust_ids:
            sel_cust_risk = st.selectbox("Select Customer to Profiler", cust_ids[:30], key="c_risk_sel")
            if st.button("Evaluate Customer Risk Profile"):
                try:
                    c_data = requests.get(f"{API_URL}/api/customer/{sel_cust_risk}").json()
                    
                    # Risk Call
                    risk_resp = requests.post(f"{API_URL}/predict/customer_cancellation", json=c_data).json()
                    risk_prob = risk_resp['cancellation_probability']
                    risk_flag = risk_resp['cancellation_risk_flag']
                    
                    st.write("---")
                    st.write(f"**Customer ID:** {sel_cust_risk}")
                    st.write(f"- Gender/Age: {c_data['customer_gender']} / {c_data['customer_age']}")
                    st.write(f"- Lifetime Cancellation Rate: {c_data['cancellation_rate']*100:.1f}%")
                    st.write(f"- Average Rating: {c_data['avg_customer_rating']} ⭐")
                    st.write(f"- Loyalty Score: {c_data['Customer_Loyalty_Score']:.2f}")
                    
                    st.markdown("#### Risk Assessment Result:")
                    if risk_flag == 1:
                        st.error(f"🚨 **HIGH RISK** (Probability: {risk_prob * 100:.1f}%)")
                        st.write("💡 *Operational Intervention:* Require advanced booking pre-payment or restrict cancellations for peak hours.")
                    else:
                        st.success(f"✅ **LOW RISK** (Probability: {risk_prob * 100:.1f}%)")
                        st.write("💡 *Operational Recommendation:* Standard dispatch flow.")
                except Exception as e:
                    st.error(f"Error fetching/predicting: {e}")
        else:
            st.info("API offline or customer data unavailable.")

    with col_r2:
        st.subheader("Driver Delay / Incompletion Risk Profiler")
        if api_online and drv_ids:
            sel_drv_risk = st.selectbox("Select Driver to Profiler", drv_ids[:30], key="d_risk_sel")
            if st.button("Evaluate Driver Risk Profile"):
                try:
                    d_data = requests.get(f"{API_URL}/api/driver/{sel_drv_risk}").json()
                    
                    # Risk Call
                    risk_resp = requests.post(f"{API_URL}/predict/driver_delay", json=d_data).json()
                    risk_prob = risk_resp['delay_probability']
                    risk_flag = risk_resp['delay_risk_flag']
                    
                    st.write("---")
                    st.write(f"**Driver ID:** {sel_drv_risk}")
                    st.write(f"- Vehicle Type: {d_data['vehicle_type']}")
                    st.write(f"- Driver Experience: {d_data['driver_experience_years']} Years")
                    st.write(f"- Lifetime Delay Rate: {d_data['delay_rate']*100:.1f}%")
                    st.write(f"- Avg Delay Min: {d_data['avg_pickup_delay_min']:.2f} mins")
                    st.write(f"- Reliability Score: {d_data['Driver_Reliability_Score']:.2f}")
                    
                    st.markdown("#### Risk Assessment Result:")
                    if risk_flag == 1:
                        st.error(f"🚨 **HIGH RISK OF DELAY** (Probability: {risk_prob * 100:.1f}%)")
                        st.write("💡 *Operational Intervention:* Proactively adjust dispatch ETA buffer (+5 mins) or prioritize alternative drivers for high-priority bookings.")
                    else:
                        st.success(f"✅ **RELIABLE / LOW RISK** (Probability: {risk_prob * 100:.1f}%)")
                        st.write("💡 *Operational Recommendation:* Normal booking assignment.")
                except Exception as e:
                    st.error(f"Error fetching/predicting: {e}")
        else:
            st.info("API offline or driver data unavailable.")
