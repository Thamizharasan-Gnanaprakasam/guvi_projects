import os
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Rapido Intelligent Mobility Insights API")

# Load models
MODELS_DIR = 'models'
try:
    ride_outcome_model = joblib.load(os.path.join(MODELS_DIR, 'ride_outcome_model.pkl'))
    fare_model = joblib.load(os.path.join(MODELS_DIR, 'fare_prediction_model.pkl'))
    customer_model = joblib.load(os.path.join(MODELS_DIR, 'customer_cancellation_model.pkl'))
    driver_model = joblib.load(os.path.join(MODELS_DIR, 'driver_delay_model.pkl'))
    print("All models loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")

# Load clean datasets for helper endpoints
DATA_DIR = 'datasets_clean'
try:
    bookings = pd.read_csv(os.path.join(DATA_DIR, 'bookings_clean.csv'))
    customers = pd.read_csv(os.path.join(DATA_DIR, 'customers_clean.csv'))
    drivers = pd.read_csv(os.path.join(DATA_DIR, 'drivers_clean.csv'))
    time_features = pd.read_csv(os.path.join(DATA_DIR, 'time_features_clean.csv'))
    
    # Pre-calculate scores and enrich datasets
    max_bookings = customers['total_bookings'].max() if customers['total_bookings'].max() > 0 else 1.0
    customers['Customer_Loyalty_Score'] = (
        (customers['total_bookings'] / max_bookings) * 0.4 +
        (customers['avg_customer_rating'] / 5.0) * 0.4 +
        (1.0 - customers['cancellation_rate']) * 0.2
    )
    
    drivers['Driver_Reliability_Score'] = (
        (drivers['acceptance_rate']) * 0.4 +
        (drivers['avg_driver_rating'] / 5.0) * 0.4 +
        (1.0 - drivers['delay_rate']) * 0.2
    )
    
    bookings['datetime'] = pd.to_datetime(bookings['datetime'])
    bookings['hour_dt'] = bookings['datetime'].dt.floor('h')
    time_features['datetime'] = pd.to_datetime(time_features['datetime'])
    time_features_renamed = time_features[['datetime', 'peak_time_flag', 'is_holiday', 'season']].rename(columns={'datetime': 'hour_dt'})
    bookings_enriched = pd.merge(bookings, time_features_renamed, on='hour_dt', how='left')
    
    customer_agg = bookings_enriched.groupby('customer_id').agg(
        avg_surge_multiplier=('surge_multiplier', 'mean'),
        rush_hour_booking_pct=('peak_time_flag', 'mean')
    ).reset_index()
    customers = pd.merge(customers, customer_agg, on='customer_id', how='left')
    customers['avg_surge_multiplier'] = customers['avg_surge_multiplier'].fillna(1.0)
    customers['rush_hour_booking_pct'] = customers['rush_hour_booking_pct'].fillna(0.0)
    
    driver_agg = bookings_enriched.groupby('driver_id').agg(
        avg_ride_distance=('ride_distance_km', 'mean'),
        high_traffic_ride_pct=('traffic_level', lambda x: (x == 'High').mean())
    ).reset_index()
    drivers = pd.merge(drivers, driver_agg, on='driver_id', how='left')
    drivers['avg_ride_distance'] = drivers['avg_ride_distance'].fillna(0.0)
    drivers['high_traffic_ride_pct'] = drivers['high_traffic_ride_pct'].fillna(0.0)
    
    print("Clean datasets loaded and enriched successfully!")
except Exception as e:
    print(f"Error loading datasets: {e}")

# Pydantic Schemas for validation
class RideOutcomeInput(BaseModel):
    city: str
    vehicle_type: str
    ride_distance_km: float
    estimated_ride_time_min: float
    traffic_level: str
    weather_condition: str
    base_fare: float
    surge_multiplier: float
    hour_of_day: int
    pickup_location: str
    drop_location: str
    customer_gender: str
    customer_age: float
    Customer_Loyalty_Score: float
    avg_customer_rating: float
    cancellation_rate: float
    driver_age: float
    driver_experience_years: float
    Driver_Reliability_Score: float
    avg_driver_rating: float
    acceptance_rate: float
    delay_rate: float

class FareInput(BaseModel):
    ride_distance_km: float
    traffic_level: str
    weather_condition: str
    hour_of_day: int
    vehicle_type: str
    surge_multiplier: float
    estimated_ride_time_min: float = 1.0

class CustomerCancellationInput(BaseModel):
    customer_gender: str
    customer_age: float
    customer_signup_days_ago: float
    preferred_vehicle_type: str
    total_bookings: float
    cancellation_rate: float
    avg_customer_rating: float
    Customer_Loyalty_Score: float
    avg_surge_multiplier: float
    rush_hour_booking_pct: float

class DriverDelayInput(BaseModel):
    driver_age: float
    driver_experience_years: float
    vehicle_type: str
    total_assigned_rides: float
    accepted_rides: float
    incomplete_rides: float
    delay_count: float
    acceptance_rate: float
    delay_rate: float
    avg_driver_rating: float
    avg_pickup_delay_min: float
    Driver_Reliability_Score: float
    avg_ride_distance: float
    high_traffic_ride_pct: float

@app.get('/health')
def health():
    return {"status": "healthy"}

@app.get('/api/customers')
def get_customer_ids():
    return customers['customer_id'].unique().tolist()

@app.get('/api/customer/{customer_id}')
def get_customer_profile(customer_id: str):
    profile = customers[customers['customer_id'] == customer_id]
    if profile.empty:
        raise HTTPException(status_code=404, detail="Customer not found")
    return profile.iloc[0].to_dict()

@app.get('/api/drivers')
def get_driver_ids():
    return drivers['driver_id'].unique().tolist()

@app.get('/api/driver/{driver_id}')
def get_driver_profile(driver_id: str):
    profile = drivers[drivers['driver_id'] == driver_id]
    if profile.empty:
        raise HTTPException(status_code=404, detail="Driver not found")
    return profile.iloc[0].to_dict()

@app.get('/api/locations')
def get_locations():
    pickups = bookings['pickup_location'].dropna().unique().tolist()
    drops = bookings['drop_location'].dropna().unique().tolist()
    cities = bookings['city'].dropna().unique().tolist()
    return {
        "pickup_locations": pickups,
        "drop_locations": drops,
        "cities": cities
    }

@app.post('/predict/ride_outcome')
def predict_ride_outcome(data: RideOutcomeInput):
    try:
        # Engineer features on the fly
        rush_hour_flag = 1 if data.hour_of_day in [8, 9, 10, 17, 18, 19, 20] else 0
        long_distance_flag = 1 if data.ride_distance_km > 12.0 else 0
        city_pair = f"{data.pickup_location}_{data.drop_location}"
        
        # Create record
        input_data = {
            'city': [data.city],
            'vehicle_type': [data.vehicle_type],
            'ride_distance_km': [data.ride_distance_km],
            'estimated_ride_time_min': [data.estimated_ride_time_min],
            'traffic_level': [data.traffic_level],
            'weather_condition': [data.weather_condition],
            'base_fare': [data.base_fare],
            'surge_multiplier': [data.surge_multiplier],
            'Rush_Hour_Flag': [rush_hour_flag],
            'Long_Distance_Flag': [long_distance_flag],
            'City_Pair': [city_pair],
            'customer_gender': [data.customer_gender],
            'customer_age': [data.customer_age],
            'Customer_Loyalty_Score': [data.Customer_Loyalty_Score],
            'avg_customer_rating': [data.avg_customer_rating],
            'cancellation_rate': [data.cancellation_rate],
            'driver_age': [data.driver_age],
            'driver_experience_years': [data.driver_experience_years],
            'Driver_Reliability_Score': [data.Driver_Reliability_Score],
            'avg_driver_rating': [data.avg_driver_rating],
            'acceptance_rate': [data.acceptance_rate],
            'delay_rate': [data.delay_rate]
        }
        
        df_input = pd.DataFrame(input_data)
        
        # Predict
        pred_idx = int(ride_outcome_model.predict(df_input)[0])
        prob = ride_outcome_model.predict_proba(df_input)[0].tolist()
        
        status_map = {0: 'Completed', 1: 'Cancelled', 2: 'Incomplete'}
        prediction = status_map.get(pred_idx, 'Unknown')
        
        return {
            "prediction": prediction,
            "probabilities": {
                "Completed": prob[0],
                "Cancelled": prob[1],
                "Incomplete": prob[2]
            }
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post('/predict/fare')
def predict_fare(data: FareInput):
    try:
        input_data = {
            'ride_distance_km': [data.ride_distance_km],
            'traffic_level': [data.traffic_level],
            'weather_condition': [data.weather_condition],
            'hour_of_day': [data.hour_of_day],
            'vehicle_type': [data.vehicle_type],
            'surge_multiplier': [data.surge_multiplier]
        }
        
        df_input = pd.DataFrame(input_data)
        pred_fare = float(fare_model.predict(df_input)[0])
        
        fare_per_km = pred_fare / data.ride_distance_km if data.ride_distance_km > 0 else 0
        fare_per_min = pred_fare / data.estimated_ride_time_min if data.estimated_ride_time_min > 0 else 0
        
        return {
            "predicted_fare": pred_fare,
            "fare_per_km": fare_per_km,
            "fare_per_min": fare_per_min
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post('/predict/customer_cancellation')
def predict_customer_cancellation(data: CustomerCancellationInput):
    try:
        input_data = {
            'customer_gender': [data.customer_gender],
            'customer_age': [data.customer_age],
            'customer_signup_days_ago': [data.customer_signup_days_ago],
            'preferred_vehicle_type': [data.preferred_vehicle_type],
            'total_bookings': [data.total_bookings],
            'cancellation_rate': [data.cancellation_rate],
            'avg_customer_rating': [data.avg_customer_rating],
            'Customer_Loyalty_Score': [data.Customer_Loyalty_Score],
            'avg_surge_multiplier': [data.avg_surge_multiplier],
            'rush_hour_booking_pct': [data.rush_hour_booking_pct]
        }
        
        df_input = pd.DataFrame(input_data)
        pred_flag = int(customer_model.predict(df_input)[0])
        prob = customer_model.predict_proba(df_input)[0].tolist()
        
        return {
            "cancellation_risk_flag": pred_flag,
            "cancellation_probability": prob[1]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post('/predict/driver_delay')
def predict_driver_delay(data: DriverDelayInput):
    try:
        input_data = {
            'driver_age': [data.driver_age],
            'driver_experience_years': [data.driver_experience_years],
            'vehicle_type': [data.vehicle_type],
            'total_assigned_rides': [data.total_assigned_rides],
            'accepted_rides': [data.accepted_rides],
            'incomplete_rides': [data.incomplete_rides],
            'delay_count': [data.delay_count],
            'acceptance_rate': [data.acceptance_rate],
            'delay_rate': [data.delay_rate],
            'avg_driver_rating': [data.avg_driver_rating],
            'avg_pickup_delay_min': [data.avg_pickup_delay_min],
            'Driver_Reliability_Score': [data.Driver_Reliability_Score],
            'avg_ride_distance': [data.avg_ride_distance],
            'high_traffic_ride_pct': [data.high_traffic_ride_pct]
        }
        
        df_input = pd.DataFrame(input_data)
        pred_flag = int(driver_model.predict(df_input)[0])
        prob = driver_model.predict_proba(df_input)[0].tolist()
        
        return {
            "delay_risk_flag": pred_flag,
            "delay_probability": prob[1]
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='0.0.0.0', port=8000)
