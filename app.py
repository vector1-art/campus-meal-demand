import base64
from datetime import date
import pandas as pd
import streamlit as st
from predict import ROOT, load_model, predict

st.set_page_config(page_title='Campus Meal Demand', page_icon=str(ROOT/'assets/favicon.png'), layout='wide')
@st.cache_data
def stylesheet():
    return (ROOT/'assets/styles.css').read_text()
st.markdown('<style>'+ stylesheet() +'</style>', unsafe_allow_html=True)
@st.cache_resource
def model_assets():
    return load_model()
@st.cache_data
def historical():
    return pd.read_csv(ROOT/'data/campus_meal_demand.csv', parse_dates=['date'])
@st.cache_data
def evaluation():
    return pd.read_csv(ROOT/'outputs/metrics.csv')

def heading(title, subtitle):
    st.title(title)
    st.caption(subtitle)

def go(page):
    st.session_state.nav = page

colors=['#D99B57','#A64E2B','#78604E']
with st.sidebar:
    st.image(str(ROOT/'assets/logo.svg'), width=110)
    st.title('Campus Meal Demand')
    st.caption('Smarter forecasts. Better meal planning.')
    st.divider()
    page=st.radio('Navigation',['Overview','Predict demand','Demand analytics','Model performance','About'],key='nav')
    st.divider()
    st.caption('Campus Meal Demand Prediction System')
    st.caption('Academic project · Educational use only')
@st.cache_data
def banner_data():
    return base64.b64encode((ROOT/'assets/cafeteria_banner.jpg').read_bytes()).decode()

@st.cache_data
def overview_data():
    df = historical()
    return len(df), df.meal_type.nunique(), df.pivot_table(index='date', columns='meal_type', values='meals_served'), df.groupby('meal_type').meals_served.sum()

@st.cache_data
def analytics_data(meals):
    df = historical()
    subset = df[df.meal_type.isin(meals)]
    return subset, subset.pivot_table(index='date', columns='meal_type', values='meals_served'), subset.groupby('meal_type').meals_served.mean(), subset.groupby('weather').meals_served.mean()

if page=='Overview':
    count, categories, trend, totals = overview_data()
    advanced = evaluation().loc[lambda x: x.model=='advanced'].iloc[0]
    heading('Campus Meal Demand','Overview · A warmer way to plan campus cafeteria meals.')
    st.info('Academic prototype — Campus Meal Demand is a student-developed school project for educational and demonstration purposes. It is not an official university service.')
    banner=banner_data()
    st.markdown(f'<div class="hero"><div class="hero-copy"><div class="eyebrow">Campus meal planning</div><h2>Predict. Plan. <span>Serve better.</span></h2><p>Explore demand patterns and forecast meals using machine learning.</p></div><img alt="Cafeteria meal" src="data:image/jpeg;base64,{banner}"></div>',unsafe_allow_html=True)
    a,b=st.columns(2)
    a.button('Predict meal demand',type='primary',on_click=go,args=('Predict demand',))
    b.button('View analytics',on_click=go,args=('Demand analytics',))
    a,b,c,d=st.columns(4)
    a.metric('Historical records',f'{count:,}'); b.metric('Meal categories',categories); c.metric('Selected model','Gradient Boosting'); d.metric('Test MAE',f'{advanced.MAE:.2f} meals')
    a,b=st.columns([2,1])
    with a:
        with st.container(border=True):
            st.subheader('Meal demand trend')
            st.line_chart(trend,color=colors)
    with b:
        with st.container(border=True):
            st.subheader('Meal demand by type')
            for meal,value in totals.items():
                st.write(f'{meal} · {value/totals.sum():.1%}')
                st.progress(float(value/totals.sum()))
    st.info('Simulated 2025 data. The model can miss extreme demand and semester-break changes.')
elif page=='Predict demand':
    heading('Predict meal demand','Choose the expected conditions for your cafeteria.')
    a,b=st.columns([3,2])
    with a:
        with st.form('prediction'):
            day=st.date_input('Date',value=date.today())
            meal=st.selectbox('Meal type',['Breakfast','Lunch','Dinner'])
            weather=st.selectbox('Expected weather',['Sunny','Cloudy','Rainy'])
            holiday=st.checkbox('Public holiday')
            submitted=st.form_submit_button('Predict meal demand',type='primary')
    with b:
        with st.container(border=True):
            st.subheader('Your forecast')
            if submitted:
                model, columns = model_assets()
                result=predict(model,columns,day,meal,weather,holiday)
                st.metric('Estimated meals',f'{result:,}')
                st.caption(f'{day} · {meal} · {weather}')
            else:
                st.write('Choose conditions and submit to see your estimate.')
            st.caption('Gradient Boosting · 11 input features')
    st.warning('Educational demonstration only. Predictions are estimates, not guaranteed counts, and should not be used for actual cafeteria purchasing or meal preparation. Weather and holiday status are supplied manually; future dates are not independently validated.')
elif page=='Demand analytics':
    heading('Demand analytics','Explore historical patterns in the simulated dataset.')
    st.info('All historical records shown here are simulated for academic purposes, not actual university cafeteria records.')
    df = historical()
    meals=st.multiselect('Meal types',sorted(df.meal_type.unique()),default=sorted(df.meal_type.unique()))
    subset, trend, by_meal, by_weather = analytics_data(tuple(sorted(meals)))
    if subset.empty: st.info('Select at least one meal type.')
    else:
        st.line_chart(trend,color=colors[:len(meals)])
        a,b=st.columns(2)
        with a:
            st.subheader('Average by meal'); st.bar_chart(by_meal,color='#A64E2B')
        with b:
            st.subheader('Average by weather'); st.bar_chart(by_weather,color='#D99B57')
        if st.checkbox('View source records'): st.dataframe(subset,hide_index=True)
elif page=='Model performance':
    metrics = evaluation()
    advanced = metrics.loc[metrics.model=='advanced'].iloc[0]
    heading('Model performance','Original reproducible Member 7/9 comparison; alternative baseline results remain unverified.')
    a,b,c=st.columns(3)
    a.metric('Test MAE',f'{advanced.MAE:.2f}'); b.metric('Test RMSE',f'{advanced.RMSE:.2f}'); c.metric('Test MAPE',f'{advanced.MAPE:.2f}%')
    st.dataframe(metrics,hide_index=True)
    st.bar_chart(metrics.set_index('model')[['MAE','RMSE']],color=['#A64E2B','#D99B57'])
    name = st.selectbox('Diagnostic chart', ['actual_vs_predicted','residual_errors','model_comparison'], format_func=lambda x: x.replace('_',' ').title())
    st.image(str(ROOT/'outputs'/f'{name}.png'))
    st.warning('Results are based on simulated data and do not establish real-world reliability. High percentage errors and missed extremes limit practical reliability. MAPE excludes zero actual demand.')
else:
    heading('About Campus Meal Demand','Campus Meal Demand Prediction System')
    st.write('Built with Python, Pandas, NumPy, scikit-learn, Joblib and Streamlit. Random Forest and Gradient Boosting were tuned using chronological validation. The final 20% of dates was held out for testing.')
    st.write('Simulated 2025 dataset. Exam weeks 10–12 are assumed ISO calendar weeks. Lag inputs are excluded from the deployed model to allow arbitrary future dates.')
    st.subheader('Academic disclaimer')
    st.write('Campus Meal Demand is a student-developed academic prototype created for a machine learning course. It is intended solely for educational, research and demonstration purposes. It is not an official university service or a production cafeteria management system. The dataset is simulated and predictions may be inaccurate. Do not rely on the forecasts for actual operational decisions without independent validation using real cafeteria data.')
    st.subheader('Future work'); st.write('Collect real cafeteria data, add academic-break and attendance features, and improve peak-demand forecasting.')
st.markdown('<div class="foot">Campus Meal Demand · Student project · Educational use only · Not an official university service</div>',unsafe_allow_html=True)
