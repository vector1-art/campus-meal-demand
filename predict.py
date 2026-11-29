from pathlib import Path
import pandas as pd
import numpy as np
import joblib
ROOT = Path(__file__).resolve().parent

def load_model():
    columns = (ROOT/'outputs/feature_columns.txt').read_text().splitlines()
    model = joblib.load(ROOT/'outputs/best_model.joblib')
    if list(model.feature_names_in_) != columns:
        raise ValueError('Model and feature list do not match')
    return model, columns

def build_input(date, meal, weather, holiday, columns):
    d = pd.Timestamp(date)
    week = int(d.isocalendar().week)
    values = {'holiday_flag': int(holiday), 'month': d.month,
              'is_weekend': int(d.dayofweek >= 5), 'semester_week': week,
              'is_exam_period': int(10 <= week <= 12)}
    for w in ['Cloudy','Rainy','Sunny']:
        values['weather_'+w] = int(weather == w)
    for m in ['Breakfast','Dinner','Lunch']:
        values['meal_type_'+m] = int(meal == m)
    if set(values) != set(columns):
        raise ValueError('Unexpected feature schema')
    return pd.DataFrame([values], columns=columns).astype(int)

def predict(model, columns, date, meal, weather, holiday):
    return int(np.maximum(0, np.rint(model.predict(build_input(date, meal, weather, holiday, columns))[0])))
