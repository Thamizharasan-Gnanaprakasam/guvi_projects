#!/usr/bin/env python3
"""
Traffic Violations Insight System - Preprocessing Module
Cleans, standardizes, and optimizes the raw dataset.
"""

import os
import time
import pandas as pd
import numpy as np

def clean_data(input_path, output_path):
    print("=" * 60)
    print("Starting Data Cleaning and Optimization Pipeline...")
    print("=" * 60)
    
    t_start = time.time()
    
    # 1. Load raw dataset
    print(f"Loading raw dataset from {input_path}...")
    t0 = time.time()
    df = pd.read_csv(input_path, low_memory=False)
    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns in {time.time() - t0:.2f} seconds.")
    
    initial_memory = df.memory_usage(deep=True).sum() / (1024 ** 2)
    print(f"Initial raw dataframe memory usage: {initial_memory:.2f} MB")
    
    # 2. Deduplication
    print("\nRemoving duplicate records...")
    t0 = time.time()
    original_len = len(df)
    df.drop_duplicates(inplace=True)
    duplicates_removed = original_len - len(df)
    print(f"Removed {duplicates_removed:,} exact duplicate rows. New size: {len(df):,} rows.")
    
    # 3. Standardize text columns (strip whitespace, uppercase)
    print("\nStandardizing text formatting (casing and spaces)...")
    text_cols = ['Agency', 'SubAgency', 'Description', 'Location', 'State', 'VehicleType', 
                 'Make', 'Model', 'Color', 'Violation Type', 'Charge', 'Article', 
                 'Race', 'Gender', 'Driver City', 'Driver State', 'DL State', 'Arrest Type']
    
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()
            # Replace empty-like strings with proper NaN or placeholder
            df[col] = df[col].replace({'', 'NAN', 'N/A', 'NULL'}, np.nan)
            
    # 4. Clean Date & Time columns and merge into unified timestamp
    print("\nParsing Date and Time columns...")
    t0 = time.time()
    # Format Date Of Stop (MM/DD/YYYY)
    df['Date Of Stop'] = pd.to_datetime(df['Date Of Stop'], format='%m/%d/%Y', errors='coerce')
    
    # Standardize time to HH:MM:SS format
    df['Time Of Stop'] = df['Time Of Stop'].fillna('00:00:00')
    
    # Merge into a unified Timestamp
    df['Timestamp'] = pd.to_datetime(
        df['Date Of Stop'].dt.strftime('%Y-%m-%d') + ' ' + df['Time Of Stop'].astype(str),
        errors='coerce'
    )
    
    # Extract components
    df['Stop Hour'] = df['Timestamp'].dt.hour.fillna(0).astype('int8')
    df['Stop Day of Week'] = df['Timestamp'].dt.day_name()
    df['Stop Month'] = df['Timestamp'].dt.month_name()
    df['Stop Year'] = df['Timestamp'].dt.year.fillna(2023).astype('int16')
    print(f"Date/Time parsed in {time.time() - t0:.2f} seconds.")
    
    # 5. Clean Geographic Coordinates
    print("\nCleaning coordinates (replacing 0.0 with NaN, validating US range)...")
    df['Latitude'] = pd.to_numeric(df['Latitude'], errors='coerce')
    df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')
    
    # Replace 0.0 values with NaN
    df.loc[df['Latitude'] == 0, 'Latitude'] = np.nan
    df.loc[df['Longitude'] == 0, 'Longitude'] = np.nan
    
    # Filter bounds to contiguous US
    invalid_coords = (
        (df['Latitude'] < 24) | (df['Latitude'] > 50) |
        (df['Longitude'] < -125) | (df['Longitude'] > -65)
    )
    df.loc[invalid_coords, ['Latitude', 'Longitude']] = np.nan
    print(f"Coordinates cleaned. Valid coordinates: {df['Latitude'].notna().sum():,} / {len(df):,}")
    
    # 6. Map and Clean Boolean Columns
    print("\nStandardizing boolean columns (Yes/No/True/False/nan)...")
    bool_cols = ['Accident', 'Belts', 'Personal Injury', 'Property Damage', 'Fatal', 
                 'Commercial License', 'HAZMAT', 'Commercial Vehicle', 'Alcohol', 
                 'Work Zone', 'Search Conducted']
    
    # Map Yes/No to True/False and handle missing values as False
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()
            df[col] = df[col].map({'YES': True, 'Y': True, 'TRUE': True, 'NO': False, 'N': False, 'FALSE': False})
            df[col] = df[col].fillna(False).astype(bool)
            
    # Contributed To Accident is boolean or string
    if 'Contributed To Accident' in df.columns:
        df['Contributed To Accident'] = df['Contributed To Accident'].astype(str).str.strip().str.upper()
        df['Contributed To Accident'] = df['Contributed To Accident'].map({'TRUE': True, 'YES': True, 'FALSE': False, 'NO': False})
        df['Contributed To Accident'] = df['Contributed To Accident'].fillna(False).astype(bool)
        
    # 7. Clean Vehicle Manufacture Year
    print("\nCleaning vehicle manufacture year...")
    df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
    invalid_years = (df['Year'] < 1960) | (df['Year'] > 2026)
    df.loc[invalid_years, 'Year'] = np.nan
    df['Year'] = df['Year'].astype('Int16')  # Int16 supports null values
    
    # 8. Demographic Normalization
    print("\nNormalizing demographics (Gender & Race)...")
    df['Gender'] = df['Gender'].fillna('UNKNOWN').replace({'U': 'UNKNOWN', 'M': 'MALE', 'F': 'FEMALE'})
    # Ensure invalid categories become UNKNOWN
    df.loc[~df['Gender'].isin(['MALE', 'FEMALE', 'UNKNOWN']), 'Gender'] = 'UNKNOWN'
    
    df['Race'] = df['Race'].fillna('OTHER')
    
    # 9. Feature Engineering
    print("\nEngineering new features (Time of Day, Violation Category, Accident Severity)...")
    t0 = time.time()
    
    # Time of Day Buckets
    conditions_tod = [
        (df['Stop Hour'] >= 4) & (df['Stop Hour'] < 10),
        (df['Stop Hour'] >= 10) & (df['Stop Hour'] < 16),
        (df['Stop Hour'] >= 16) & (df['Stop Hour'] < 22),
    ]
    choices_tod = ['Morning', 'Afternoon', 'Evening']
    df['Time of Day'] = np.select(conditions_tod, choices_tod, default='Night')
    
    # Violation Category
    desc_upper = df['Description'].fillna('')
    charge_str = df['Charge'].fillna('')
    is_alc_col = df['Alcohol']
    
    is_speeding = desc_upper.str.contains('SPEED|EXCEEDING') | charge_str.str.startswith('21-8')
    is_license = desc_upper.str.contains('LICENSE') | charge_str.str.startswith('16-')
    is_registration = desc_upper.str.contains('REGISTRATION|PLATE|CARD|UNREGISTERED') | charge_str.str.startswith('13-')
    is_traffic_control = desc_upper.str.contains('STOP SIGN|TRAFFIC CONTROL|RED LIGHT|OBEY|YIELD') | charge_str.str.startswith('21-2') | charge_str.str.startswith('21-7')
    is_seatbelt = desc_upper.str.contains('BELT|RESTRAINT|CHILD')
    is_distracted = desc_upper.str.contains('PHONE|TEXT|CELL|TELEPHONE')
    is_dui = desc_upper.str.contains('ALCOHOL|DUI|DWI|UNDER THE INFLUENCE|DRUG|INTOXICATED') | is_alc_col
    is_reckless = desc_upper.str.contains('NEGLIGENT|RECKLESS|CARELESS')
    
    conditions_cat = [
        is_speeding,
        is_license,
        is_registration,
        is_traffic_control,
        is_seatbelt,
        is_distracted,
        is_dui,
        is_reckless
    ]
    choices_cat = [
        'Speeding',
        'License',
        'Registration',
        'Traffic Control',
        'Seatbelt',
        'Distracted Driving',
        'DUI/Alcohol',
        'Reckless/Negligent'
    ]
    df['Violation Category'] = np.select(conditions_cat, choices_cat, default='Other')
    
    # Accident Severity Index
    conditions_severity = [
        df['Fatal'] == True,
        df['Personal Injury'] == True,
        df['Property Damage'] == True,
        (df['Accident'] == True) | (df['Contributed To Accident'] == True)
    ]
    choices_severity = ['Fatal', 'Injury', 'Property Damage', 'Accident (Unspecified)']
    df['Accident Severity'] = np.select(conditions_severity, choices_severity, default='None')
    print(f"Features engineered in {time.time() - t0:.2f} seconds.")
    
    # 10. Memory Optimization via Downcasting and Categorical Conversion
    print("\nOptimizing datatypes for memory efficiency...")
    t0 = time.time()
    
    # Downcast floats
    df['Latitude'] = df['Latitude'].astype('float32')
    df['Longitude'] = df['Longitude'].astype('float32')
    
    # Select categorical columns
    categorical_cols = [
        'Agency', 'SubAgency', 'Race', 'Gender', 'Violation Type', 'State', 
        'DL State', 'Driver State', 'Arrest Type', 'VehicleType', 'Color', 
        'Search Disposition', 'Search Outcome', 'Search Reason', 'Search Reason For Stop', 
        'Search Type', 'Search Arrest Reason', 'Time of Day', 'Violation Category', 
        'Accident Severity', 'Stop Month', 'Stop Day of Week'
    ]
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].astype('category')
            
    # Keep UUID, Timestamp, Description, Location, Charge, and Article as strings/datetimes
    # Let's drop the Geolocation column because it's completely redundant with Latitude/Longitude and takes lots of space
    if 'Geolocation' in df.columns:
        df.drop(columns=['Geolocation'], inplace=True)
        
    print(f"Datatypes optimized in {time.time() - t0:.2f} seconds.")
    
    # Compute final memory usage
    final_memory = df.memory_usage(deep=True).sum() / (1024 ** 2)
    print(f"Final dataframe memory usage: {final_memory:.2f} MB")
    print(f"Memory saved: {initial_memory - final_memory:.2f} MB ({((initial_memory - final_memory) / initial_memory) * 100:.1f}% reduction)")
    
    # 11. Save cleaned dataset as Parquet
    print(f"\nSaving preprocessed dataset to parquet format: {output_path}...")
    t0 = time.time()
    # Ensure target directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_parquet(output_path, index=False, compression='snappy')
    print(f"Saved parquet in {time.time() - t0:.2f} seconds.")
    
    print("\nData distributions post-cleaning:")
    print("-" * 40)
    print(f"Total Stops: {len(df['SeqID'].unique()):,}")
    print(f"Total Violation Records (Charges): {len(df):,}")
    print("\nViolation Categories:")
    print(df['Violation Category'].value_counts(dropna=False))
    print("\nAccident Severity:")
    print(df['Accident Severity'].value_counts(dropna=False))
    
    t_end = time.time()
    print("=" * 60)
    print(f"Cleaning pipeline completed successfully in {t_end - t_start:.2f} seconds.")
    print("=" * 60)

if __name__ == "__main__":
    raw_path = "dataset/Traffic_Violations.csv"
    cleaned_path = "dataset/Traffic_Violations_Cleaned.parquet"
    
    if os.path.exists(raw_path):
        clean_data(raw_path, cleaned_path)
    else:
        print(f"Error: Raw dataset not found at {raw_path}")
