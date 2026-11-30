# Campus Meal Demand

*Smarter forecasts. Better meal planning.*

[![Live Demo](https://img.shields.io/badge/Live_Demo-Campus_Meal_Demand-C2673B?style=for-the-badge&logo=streamlit&logoColor=white)](https://mealforecast.streamlit.app)


![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white) ![Academic project](https://img.shields.io/badge/Academic-Project-78716C)
https://campus-meal-demand.streamlit.app/
## Project overview

Campus Meal Demand is an academic machine learning prototype for estimating cafeteria meal demand using historical simulated records, calendar information, weather and meal type. It demonstrates how forecasting could support meal planning and reduce shortages and waste.

## Live application

**[Launch Campus Meal Demand](https://mealforecast.streamlit.app)** — no local installation required.

**Hosting notice:** The application is hosted on Streamlit Community Cloud and may sleep after inactivity. If prompted, click “Yes, get this app back up!” and wait for it to restart.

## Dataset

[View the dataset (CSV)](data/campus_meal_demand.csv). The simulated dataset contains 1,095 meal-session records covering 2025, with breakfast, lunch and dinner observations. It records meals served, not unique students.

## Application features

- Overview dashboard
- Meal demand prediction
- Historical demand analytics
- Model performance and diagnostic charts
- About page and academic limitations

## Technologies

Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit and CSS. The advanced modelling work compares Random Forest and Gradient Boosting; the dashboard uses the selected advanced model. Evaluation includes MAE, RMSE and MAPE.


## Running locally (Windows, Python 3.13)
Extract the ZIP, open the Campus_Meal_Demand folder in VS Code, then run:

```powershell
py -3.13 -m pip install -r requirements.txt
py -3.13 test_prediction.py
py -3.13 -m streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501). Stop with Ctrl+C.

## Files and integration
- app.py: Streamlit interface with five pages.
- predict.py: builds the exact 11 training features in saved order and loads the trusted Member 8 model.
- test_prediction.py: checks all 219 held-out predictions against Member 8's saved predictions.
- data/: Member 2 simulated historical dataset.
- outputs/: Member 8 model, feature list, predictions and validation results; original reproducible Member 9 metrics and plots.
- requirements.txt: training dependency versions plus Streamlit.

To use your locally trained model, replace the bundled best_model.joblib, feature_columns.txt and advanced_predictions.csv together with your own Member 8 outputs, then rerun the test. Only load trusted joblib files. If your model changes, regenerate Member 9 metrics and plots before updating the dashboard.

## Method and limitations
Date produces month, weekend, ISO week and assumed exam weeks 10–12. Weather and meal type are one-hot encoded; holiday is supplied manually. No lag features are used. Predictions are rounded and clipped at zero as in training. The dataset is simulated and covers 2025; the model may miss extreme demand and academic breaks. The performance page uses the original reproducible baseline comparison, not the later unverified alternative baseline files. Analytics and performance pages are optional extensions to the required predictor.

## Verification
Prediction integration test passed on all 219 records in the build environment. Python syntax checks passed. Streamlit is not installed in that environment, so the browser interface still needs local testing. Open each page, submit a prediction, and confirm the charts load before submission.

## Campus Meal Demand redesign
Warm minimalist theme, local SVG logo and favicon, generated cafeteria banner, responsive CSS, branded navigation and charts. Run from this folder so Streamlit reads `.streamlit/config.toml`. No new Python dependencies. Browser rendering still needs local verification. The model and evaluation assets are unchanged.

## Academic disclaimer
Campus Meal Demand is a student-developed school project for educational and demonstration purposes only. It is not an official university service. Data is simulated and predictions are not validated for real cafeteria operations. Academic notices appear throughout the interface.

## Performance edition
Page-specific loading, cached chart summaries and JPEG banner. Select one diagnostic chart at a time; source records are loaded into the UI only when requested. Browser speed has not been benchmarked.
