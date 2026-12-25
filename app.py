import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title='Hotel Booking Analytics', page_icon='🏨', layout='wide')
st.title('🏨 Hotel Booking & Cancellation Analytics')
st.caption('LG-4 | Foundations of Data Science | Hotel Booking Demand')
px.defaults.template = 'plotly_dark'
months = ['January','February','March','April','May','June','July','August','September','October','November','December']

uploaded = st.sidebar.file_uploader('Upload hotel_bookings.csv', type='csv')
if uploaded is not None:
    df = pd.read_csv(uploaded)
elif Path('hotel_bookings.csv').exists():
    df = pd.read_csv('hotel_bookings.csv')
else:
    st.info('Upload the Kaggle hotel_bookings.csv file in the sidebar.')
    st.stop()

# Data cleaning and feature engineering
missing = df.isnull().sum()
df['children'] = df['children'].fillna(0)
df['country'] = df['country'].fillna('Unknown')
df['total_guests'] = df['adults'] + df['children'] + df['babies']
df['total_nights'] = df['stays_in_week_nights'] + df['stays_in_weekend_nights']
df['Status'] = df['is_canceled'].map({0:'Not canceled',1:'Canceled'})

# Sidebar filters
hotel = st.sidebar.selectbox('Hotel', ['All'] + sorted(df['hotel'].unique().tolist()))
year = st.sidebar.selectbox('Arrival year', ['All'] + sorted(df['arrival_date_year'].unique().tolist()))
month = st.sidebar.selectbox('Arrival month', ['All'] + months)
data = df.copy()
if hotel != 'All':
    data = data[data['hotel'] == hotel]
if year != 'All':
    data = data[data['arrival_date_year'] == year]
if month != 'All':
    data = data[data['arrival_date_month'] == month]
if data.empty:
    st.warning('No bookings match these filters.')
    st.stop()

# Key performance indicators
canceled = int(data['is_canceled'].sum())
a,b,c,d = st.columns(4)
a.metric('Total bookings', f'{len(data):,}')
b.metric('Canceled', f'{canceled:,}')
c.metric('Not canceled', f'{len(data)-canceled:,}')
d.metric('Cancellation rate', f'{np.mean(data["is_canceled"])*100:.2f}%')

overview, explore, advanced, prediction = st.tabs(['Overview','Data analysis','Advanced charts','Prediction'])
with overview:
    left,right = st.columns(2)
    status = data['Status'].value_counts().rename_axis('Status').reset_index(name='Bookings')
    left.plotly_chart(px.pie(status,names='Status',values='Bookings',hole=.5,title='Booking status'),use_container_width=True)
    rates = data.groupby('hotel')['is_canceled'].mean().reset_index(name='Rate')
    rates['Rate'] *= 100
    right.plotly_chart(px.bar(rates,x='hotel',y='Rate',color='hotel',title='Cancellation rate by hotel (%)'),use_container_width=True)
    monthly = data.groupby(['arrival_date_year','arrival_date_month','hotel']).size().reset_index(name='Bookings')
    monthly['Date'] = pd.to_datetime(monthly['arrival_date_year'].astype(str)+'-'+monthly['arrival_date_month'],format='%Y-%B')
    monthly = monthly.sort_values('Date')
    st.plotly_chart(px.line(monthly,x='Date',y='Bookings',color='hotel',markers=True,title='Monthly booking trends'),use_container_width=True)
    yearly = data.groupby(['arrival_date_year','hotel']).size().reset_index(name='Bookings').sort_values('arrival_date_year')
    st.plotly_chart(px.bar(yearly,x='hotel',y='Bookings',color='hotel',animation_frame='arrival_date_year',range_y=[0,yearly['Bookings'].max()*1.15],title='Animated yearly bookings'),use_container_width=True)
    st.caption('2015 and 2017 have partial-year coverage. Select All years to play the animation.')
with explore:
    st.subheader('Dataset and descriptive statistics')
    st.dataframe(data.head(20))
    st.write('Missing values before cleaning (full dataset)')
    st.dataframe(missing[missing>0])
    features = ['lead_time','total_guests','total_nights','adr','is_canceled']
    st.dataframe(data[features].describe())
    left,right = st.columns(2)
    left.plotly_chart(px.histogram(data,x='lead_time',color='Status',nbins=30,title='Advance booking distribution'),use_container_width=True)
    right.plotly_chart(px.box(data,x='hotel',y='adr',color='hotel',title='Daily rate distribution'),use_container_width=True)
    st.plotly_chart(px.imshow(data[features].corr(),zmin=-1,zmax=1,text_auto='.2f',color_continuous_scale='RdBu_r',title='Correlation heatmap'),use_container_width=True)
with advanced:
    countries = data[data['country'].str.len()==3]['country'].value_counts().rename_axis('Country').reset_index(name='Bookings')
    st.plotly_chart(px.choropleth(countries,locations='Country',color='Bookings',title='Bookings by customer country'),use_container_width=True)
    sample = data.sample(min(1000,len(data)),random_state=42)
    st.plotly_chart(px.scatter_3d(sample,x='lead_time',y='total_guests',z='adr',color='Status',title='3D booking analysis (sample)'),use_container_width=True)
    st.plotly_chart(px.scatter(sample,x='lead_time',y='adr',color='Status',title='Lead time vs daily rate (sample)'),use_container_width=True)
    segment = data.groupby(['hotel','market_segment']).size().reset_index(name='Bookings')
    st.plotly_chart(px.treemap(segment,path=['hotel','market_segment'],values='Bookings',title='Market segments'),use_container_width=True)
with prediction:
    st.caption('Model uses the full dataset, independent of dashboard filters.')
    X = df[['lead_time','total_guests','total_nights']]
    y = df['is_canceled']
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model = DecisionTreeClassifier(max_depth=4,random_state=42)
    model.fit(X_train,y_train)
    pred = model.predict(X_test)
    st.metric('Test accuracy',f'{accuracy_score(y_test,pred)*100:.2f}%')
    st.plotly_chart(px.imshow(confusion_matrix(y_test,pred),x=['Not canceled','Canceled'],y=['Not canceled','Canceled'],text_auto=True,labels={'x':'Predicted','y':'Actual'},title='Confusion matrix'),use_container_width=True)
    st.dataframe(pd.DataFrame(classification_report(y_test,pred,output_dict=True,zero_division=0)).T)
    lead = st.number_input('Advance booking days',min_value=0,value=30)
    guests = st.number_input('Total guests',min_value=1,value=2)
    nights = st.number_input('Total nights',min_value=0,value=3)
    if st.button('Predict cancellation'):
        new = pd.DataFrame([[lead,guests,nights]],columns=X.columns)
        result = model.predict(new)[0]
        st.write('Predicted: Canceled' if result==1 else 'Predicted: Not canceled')
    st.caption('Educational prediction only. Do not use it to deny customer bookings.')
st.caption('Source: Kaggle Hotel Booking Demand | Historical data, not live hotel records.')
