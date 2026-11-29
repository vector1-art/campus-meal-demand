from predict import ROOT, load_model, predict
import pandas as pd
model, cols = load_model()
df = pd.read_csv(ROOT/'data/campus_meal_demand.csv')
expected = pd.read_csv(ROOT/'outputs/advanced_predictions.csv')
joined = expected.merge(df, on=['date','meal_type'], validate='one_to_one')
assert len(joined) == len(expected) == 219
assert (joined.actual == joined.meals_served).all()
for r in joined.itertuples():
    assert predict(model, cols, r.date, r.meal_type, r.weather, r.holiday_flag) == r.predicted, r
print('PASS: all 219 held-out predictions reproduced by the app prediction function.')
