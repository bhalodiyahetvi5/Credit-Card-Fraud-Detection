import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

st.title("🛡️ Credit Card Fraud Detection Dashboard")
st.write("This app uses Machine Learning to identify fraudulent transactions.")

# Load Data
@st.cache_data
def load_data():
    df = pd.read_csv('creditcard.csv')
    return df

data = load_data()

if st.checkbox('Show Raw Data'):
    st.write(data.head())

# Balancing Logic
fraud_df = data[data['Class'] == 1]
legit_df = data[data['Class'] == 0].sample(n=len(fraud_df), random_state=42)
balanced_df = pd.concat([fraud_df, legit_df])

X = balanced_df.drop('Class', axis=1)
y = balanced_df['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Display Results
st.header("Model Performance")
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax)
plt.ylabel('Actual')
plt.xlabel('Predicted')
st.pyplot(fig)

st.success("Analysis Complete! The model caught the fraud cases shown in the bottom-right box.")