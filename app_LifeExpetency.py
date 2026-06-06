

import streamlit as st
import joblib
import numpy as np

st.title("Life Expectancy Prediction")
#add a description of the app
st.write("Enter the Details to predict life expectancy.")    
#add picture of mobile phone
st.image("Image.png", width=700, caption="Life Expectancy Prediction App")     


# Load the trained model and scaler
model = joblib.load('LifeExpetency.pkl')
scaler = joblib.load('LifeExpetencyScaler.pkl') 
# Create input fields for person to enter details
year = st.number_input("Year", min_value=0)
status = st.selectbox("Status", options=["Developed", "Developing"])
if status == 'Developed':
    status = 1
else:
    status = 0
adult_mortality = st.number_input("Adult Mortality (per 1000 population)", min_value=0)
infant_deaths = st.number_input("Infant Deaths (per 1000 live births)", min_value=0)
alcohol = st.number_input("Alcohol Consumption (liters per capita)", min_value=0.0)
percentage_expenditure = st.number_input("Percentage Expenditure on Health", min_value=0.0)
Haepatitis_B = st.number_input("Hepatitis B Immunization Coverage (%)", min_value=0.0)
Measles = st.number_input("Measles Cases (per 1000 population)", min_value=0)#  

bmi = st.number_input("BMI", min_value=0.0) 
under_five_deaths = st.number_input("Under-Five Deaths (per 1000 live births)", min_value=0)
polio = st.number_input("Polio Immunization Coverage (%)", min_value=0.0)
total_expenditure = st.number_input("Total Expenditure on Health (% of GDP)", min_value=0.0)
diphtheria = st.number_input("Diphtheria Immunization Coverage (%)", min_value=0.0)
hiv_aids = st.number_input("HIV/AIDS Deaths (per 1000 live births)", min_value=0.0)
gdp = st.number_input("GDP per Capita", min_value=0.0) 

population = st.number_input("Population", min_value=0)
thinness_1_19_years = st.number_input("Thinness (1-19 years)", min_value=0.0)
thinness_5_9_years = st.number_input("Thinness (5-9 years)", min_value=0.0)
income_composition_of_resources = st.number_input("Income Composition of Resources", min_value=0.0)
schooling = st.number_input("Schooling (years)", min_value=0.0)

# Create a button to trigger the prediction
if st.button("Predict Life Expectancy"):
    # Create a feature array
    features = np.array([[year, status, adult_mortality, infant_deaths, alcohol, percentage_expenditure, Haepatitis_B, Measles, bmi, under_five_deaths, polio, total_expenditure, diphtheria, hiv_aids, gdp, population, thinness_1_19_years, thinness_5_9_years, income_composition_of_resources, schooling]])
    # Scale the features
    features_scaled = scaler.transform(features)
    # Make the prediction
    prediction = model.predict(features_scaled)
    # Display the prediction
    st.write(f"Predicted Life Expectancy: {prediction[0]:.2f}")