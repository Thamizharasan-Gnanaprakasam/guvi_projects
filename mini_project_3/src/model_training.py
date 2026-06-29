import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, root_mean_squared_error, mean_absolute_error, r2_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Import data preparation functions
from data_preprocessing import (
    load_and_prepare_data,
    get_ride_outcome_features,
    get_fare_prediction_features,
    get_customer_cancellation_features,
    get_driver_delay_features
)

# Create models directory
os.makedirs('models', exist_ok=True)

def build_preprocessing_pipeline(cat_cols, num_cols):
    """
    Creates a preprocessor pipeline using ColumnTransformer.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols)
        ]
    )
    return preprocessor

def train_and_tune_model(X, y, cat_cols, num_cols, model_type='classifier', param_grid=None, scoring=None):
    """
    Trains a model pipeline with hyperparameter tuning.
    """
    # Train-test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Preprocessor
    preprocessor = build_preprocessing_pipeline(cat_cols, num_cols)
    
    # Base estimator
    if model_type == 'classifier':
        estimator = RandomForestClassifier(random_state=42, n_jobs=-1, class_weight='balanced')
    else:
        estimator = RandomForestRegressor(random_state=42, n_jobs=-1)
        
    # Pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', estimator)
    ])
    
    # Grid Search
    if param_grid:
        grid_search = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=3,
            scoring=scoring,
            n_jobs=-1,
            verbose=1
        )
        print("Running grid search hyperparameter tuning...")
        grid_search.fit(X_train, y_train)
        best_pipeline = grid_search.best_estimator_
        print("Best params:", grid_search.best_params_)
    else:
        print("Training base pipeline without tuning...")
        pipeline.fit(X_train, y_train)
        best_pipeline = pipeline
        
    # Evaluate
    y_pred = best_pipeline.predict(X_test)
    
    metrics = {}
    if model_type == 'classifier':
        metrics['accuracy'] = accuracy_score(y_test, y_pred)
        num_classes = len(np.unique(y))
        if num_classes > 2:
            metrics['f1'] = f1_score(y_test, y_pred, average='weighted')
            y_prob = best_pipeline.predict_proba(X_test)
            metrics['auc'] = roc_auc_score(y_test, y_prob, multi_class='ovr', average='weighted')
        else:
            metrics['f1'] = f1_score(y_test, y_pred)
            y_prob = best_pipeline.predict_proba(X_test)[:, 1]
            metrics['auc'] = roc_auc_score(y_test, y_prob)
        metrics['cm'] = confusion_matrix(y_test, y_pred).tolist()
    else:
        metrics['rmse'] = root_mean_squared_error(y_test, y_pred)
        metrics['mae'] = mean_absolute_error(y_test, y_pred)
        metrics['r2'] = r2_score(y_test, y_pred)
        
    return best_pipeline, metrics

def main():
    print("Loading and preparing datasets...")
    bookings, customers, drivers, location_demand, time_features = load_and_prepare_data()
    
    # ----------------- Model 1: Ride Outcome Model -----------------
    print("\n=============================================")
    print("TRAINING MODEL 1: Ride Outcome Prediction (Multi-class)")
    X1, y1 = get_ride_outcome_features(bookings, customers, drivers)
    cat_cols1 = ['city', 'vehicle_type', 'traffic_level', 'weather_condition', 'City_Pair', 'customer_gender']
    num_cols1 = [
        'ride_distance_km', 'estimated_ride_time_min', 'base_fare', 'surge_multiplier',
        'Rush_Hour_Flag', 'Long_Distance_Flag', 'customer_age', 'Customer_Loyalty_Score',
        'avg_customer_rating', 'cancellation_rate', 'driver_age', 'driver_experience_years',
        'Driver_Reliability_Score', 'avg_driver_rating', 'acceptance_rate', 'delay_rate'
    ]
    
    # Use smaller grids for faster training
    param_grid1 = {
        'model__max_depth': [10, 15],
        'model__n_estimators': [50, 100]
    }
    
    pipeline1, metrics1 = train_and_tune_model(
        X1, y1, cat_cols1, num_cols1,
        model_type='classifier',
        param_grid=param_grid1,
        scoring='accuracy'
    )
    print("Ride Outcome Prediction Metrics:")
    print(f"  Accuracy: {metrics1['accuracy']:.4f}")
    print(f"  F1 Score: {metrics1['f1']:.4f}")
    print(f"  AUC:      {metrics1['auc']:.4f}")
    print(f"  Confusion Matrix: {metrics1['cm']}")
    joblib.dump(pipeline1, 'models/ride_outcome_model.pkl')
    
    # ----------------- Model 2: Fare Prediction Model -----------------
    print("\n=============================================")
    print("TRAINING MODEL 2: Fare Prediction Model (Regression)")
    X2, y2 = get_fare_prediction_features(bookings)
    cat_cols2 = ['traffic_level', 'weather_condition', 'vehicle_type']
    num_cols2 = ['ride_distance_km', 'hour_of_day', 'surge_multiplier']
    
    param_grid2 = {
        'model__max_depth': [8, 12],
        'model__n_estimators': [50, 100]
    }
    
    pipeline2, metrics2 = train_and_tune_model(
        X2, y2, cat_cols2, num_cols2,
        model_type='regressor',
        param_grid=param_grid2,
        scoring='neg_root_mean_squared_error'
    )
    print("Fare Prediction Metrics:")
    print(f"  RMSE: {metrics2['rmse']:.4f}")
    print(f"  MAE:  {metrics2['mae']:.4f}")
    print(f"  R2:   {metrics2['r2']:.4f}")
    avg_fare = y2.mean()
    print(f"  RMSE as % of Avg Fare: {metrics2['rmse'] / avg_fare * 100:.2f}%")
    joblib.dump(pipeline2, 'models/fare_prediction_model.pkl')
    
    # ----------------- Model 3: Customer Cancellation Risk Model -----------------
    print("\n=============================================")
    print("TRAINING MODEL 3: Customer Cancellation Risk Model (Binary)")
    X3, y3 = get_customer_cancellation_features(customers)
    cat_cols3 = ['customer_gender', 'preferred_vehicle_type']
    num_cols3 = [
        'customer_age', 'customer_signup_days_ago', 'total_bookings',
        'cancellation_rate', 'avg_customer_rating', 'Customer_Loyalty_Score',
        'avg_surge_multiplier', 'rush_hour_booking_pct'
    ]
    
    param_grid3 = {
        'model__max_depth': [5, 8],
        'model__n_estimators': [50, 100]
    }
    
    pipeline3, metrics3 = train_and_tune_model(
        X3, y3, cat_cols3, num_cols3,
        model_type='classifier',
        param_grid=param_grid3,
        scoring='accuracy'
    )
    print("Customer Cancellation Risk Metrics:")
    print(f"  Accuracy: {metrics3['accuracy']:.4f}")
    print(f"  F1 Score: {metrics3['f1']:.4f}")
    print(f"  AUC:      {metrics3['auc']:.4f}")
    joblib.dump(pipeline3, 'models/customer_cancellation_model.pkl')
    
    # ----------------- Model 4: Driver Delay Prediction Model -----------------
    print("\n=============================================")
    print("TRAINING MODEL 4: Driver Delay Prediction Model (Binary)")
    X4, y4 = get_driver_delay_features(drivers)
    cat_cols4 = ['vehicle_type']
    num_cols4 = [
        'driver_age', 'driver_experience_years', 'total_assigned_rides',
        'accepted_rides', 'incomplete_rides', 'delay_count', 'acceptance_rate',
        'delay_rate', 'avg_driver_rating', 'avg_pickup_delay_min',
        'Driver_Reliability_Score', 'avg_ride_distance', 'high_traffic_ride_pct'
    ]
    
    param_grid4 = {
        'model__max_depth': [5, 8],
        'model__n_estimators': [50, 100]
    }
    
    pipeline4, metrics4 = train_and_tune_model(
        X4, y4, cat_cols4, num_cols4,
        model_type='classifier',
        param_grid=param_grid4,
        scoring='accuracy'
    )
    print("Driver Delay Prediction Metrics:")
    print(f"  Accuracy: {metrics4['accuracy']:.4f}")
    print(f"  F1 Score: {metrics4['f1']:.4f}")
    print(f"  AUC:      {metrics4['auc']:.4f}")
    joblib.dump(pipeline4, 'models/driver_delay_model.pkl')
    print("\nAll models trained and saved to models/ directory successfully!")

if __name__ == '__main__':
    main()
