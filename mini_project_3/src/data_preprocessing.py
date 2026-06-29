import pandas as pd
import numpy as np
import os

def load_and_prepare_data(data_dir='datasets_clean'):
    """
    Loads all clean datasets and applies common feature engineering (scores, flags).
    """
    bookings = pd.read_csv(os.path.join(data_dir, 'bookings_clean.csv'))
    customers = pd.read_csv(os.path.join(data_dir, 'customers_clean.csv'))
    drivers = pd.read_csv(os.path.join(data_dir, 'drivers_clean.csv'))
    location_demand = pd.read_csv(os.path.join(data_dir, 'location_demand_clean.csv'))
    time_features = pd.read_csv(os.path.join(data_dir, 'time_features_clean.csv'))
    
    # 1. Convert datetime columns
    bookings['datetime'] = pd.to_datetime(bookings['datetime'])
    time_features['datetime'] = pd.to_datetime(time_features['datetime'])
    
    # 2. Add custom Customer_Loyalty_Score to customers
    # Score formula based on total_bookings, rating, and cancellation_rate
    # Normalize components to [0, 1]
    max_bookings = customers['total_bookings'].max() if customers['total_bookings'].max() > 0 else 1.0
    customers['Customer_Loyalty_Score'] = (
        (customers['total_bookings'] / max_bookings) * 0.4 +
        (customers['avg_customer_rating'] / 5.0) * 0.4 +
        (1.0 - customers['cancellation_rate']) * 0.2
    )
    
    # 3. Add custom Driver_Reliability_Score to drivers
    # Score formula based on acceptance_rate, rating, and delay_rate
    drivers['Driver_Reliability_Score'] = (
        (drivers['acceptance_rate']) * 0.4 +
        (drivers['avg_driver_rating'] / 5.0) * 0.4 +
        (1.0 - drivers['delay_rate']) * 0.2
    )
    
    # 4. Enrich customers with booking-level aggregations
    # Peak-time bookings proportion, Avg surge experienced
    # Floor datetime to hour in bookings to merge with time_features for peak time flag
    bookings['hour_dt'] = bookings['datetime'].dt.floor('h')
    time_features_renamed = time_features[['datetime', 'peak_time_flag', 'is_holiday', 'season']].rename(columns={'datetime': 'hour_dt'})
    bookings_enriched = pd.merge(bookings, time_features_renamed, on='hour_dt', how='left')
    
    customer_agg = bookings_enriched.groupby('customer_id').agg(
        avg_surge_multiplier=('surge_multiplier', 'mean'),
        rush_hour_booking_pct=('peak_time_flag', 'mean')
    ).reset_index()
    
    customers = pd.merge(customers, customer_agg, on='customer_id', how='left')
    customers['avg_surge_multiplier'] = customers['avg_surge_multiplier'].fillna(1.0)
    customers['rush_hour_booking_pct'] = customers['rush_hour_booking_pct'].fillna(0.0)
    
    # 5. Enrich drivers with booking-level aggregations
    driver_agg = bookings_enriched.groupby('driver_id').agg(
        avg_ride_distance=('ride_distance_km', 'mean'),
        high_traffic_ride_pct=('traffic_level', lambda x: (x == 'High').mean())
    ).reset_index()
    
    drivers = pd.merge(drivers, driver_agg, on='driver_id', how='left')
    drivers['avg_ride_distance'] = drivers['avg_ride_distance'].fillna(0.0)
    drivers['high_traffic_ride_pct'] = drivers['high_traffic_ride_pct'].fillna(0.0)
    
    return bookings_enriched, customers, drivers, location_demand, time_features

def get_ride_outcome_features(bookings, customers, drivers):
    """
    Builds features and targets for Model 1: Ride Outcome Prediction (Multi-class classification).
    """
    # Merge bookings with customer and driver profiles
    df = pd.merge(bookings, customers, on='customer_id', how='left', suffixes=('', '_cust'))
    df = pd.merge(df, drivers, on='driver_id', how='left', suffixes=('', '_drv'))
    
    # Feature engineering
    df['Rush_Hour_Flag'] = df['peak_time_flag'].fillna(0).astype(int)
    df['Long_Distance_Flag'] = (df['ride_distance_km'] > 12.0).astype(int)
    df['City_Pair'] = df['pickup_location'].astype(str) + "_" + df['drop_location'].astype(str)
    
    # Target
    # booking_status: Completed (0), Cancelled (1), Incomplete (2)
    status_map = {'Completed': 0, 'Cancelled': 1, 'Incomplete': 2}
    y = df['booking_status'].map(status_map)
    
    # Features
    feature_cols = [
        'city', 'vehicle_type', 'ride_distance_km', 'estimated_ride_time_min',
        'traffic_level', 'weather_condition', 'base_fare', 'surge_multiplier',
        'Rush_Hour_Flag', 'Long_Distance_Flag', 'City_Pair',
        'customer_gender', 'customer_age', 'Customer_Loyalty_Score', 'avg_customer_rating', 'cancellation_rate',
        'driver_age', 'driver_experience_years', 'Driver_Reliability_Score', 'avg_driver_rating', 'acceptance_rate', 'delay_rate'
    ]
    X = df[feature_cols].copy()
    
    return X, y

def get_fare_prediction_features(bookings):
    """
    Builds features and targets for Model 2: Fare Prediction Model (Regression).
    """
    df = bookings.copy()
    
    # Target: booking_value
    y = df['booking_value']
    
    # Features as specified: Distance, Traffic & weather, Time of day, Vehicle type, Surge dynamics
    feature_cols = [
        'ride_distance_km', 'traffic_level', 'weather_condition',
        'hour_of_day', 'vehicle_type', 'surge_multiplier'
    ]
    X = df[feature_cols].copy()
    
    return X, y

def get_customer_cancellation_features(customers):
    """
    Builds features and targets for Model 3: Customer Cancellation Risk Model (Binary classification).
    """
    df = customers.copy()
    
    # Target: customer_cancel_flag
    y = df['customer_cancel_flag']
    
    # Features
    feature_cols = [
        'customer_gender', 'customer_age', 'customer_signup_days_ago',
        'preferred_vehicle_type', 'total_bookings', 'cancellation_rate',
        'avg_customer_rating', 'Customer_Loyalty_Score', 'avg_surge_multiplier',
        'rush_hour_booking_pct'
    ]
    X = df[feature_cols].copy()
    
    return X, y

def get_driver_delay_features(drivers):
    """
    Builds features and targets for Model 4: Driver Delay Prediction Model (Binary classification).
    """
    df = drivers.copy()
    
    # Target: driver_delay_flag
    y = df['driver_delay_flag']
    
    # Features
    feature_cols = [
        'driver_age', 'driver_experience_years', 'vehicle_type',
        'total_assigned_rides', 'accepted_rides', 'incomplete_rides',
        'delay_count', 'acceptance_rate', 'delay_rate', 'avg_driver_rating',
        'avg_pickup_delay_min', 'Driver_Reliability_Score', 'avg_ride_distance',
        'high_traffic_ride_pct'
    ]
    X = df[feature_cols].copy()
    
    return X, y
