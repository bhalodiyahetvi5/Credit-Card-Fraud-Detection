import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

def run_project():
    print("1. Loading Data...")
    df = pd.read_csv(r'C:\Users\91630\OneDrive\Desktop\Mouni\projects\fraud detection\creditcard.csv')

    print("2. Preprocessing & Balancing...")
    # Standardize the amount
    scaler = StandardScaler()
    df['scaled_amount'] = scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    df = df.drop(['Time', 'Amount'], axis=1)

    # MANUAL BALANCING (Bypassing SMOTE to fix your error)
    fraud_df = df[df['Class'] == 1]
    legit_df = df[df['Class'] == 0].sample(n=len(fraud_df), random_state=42)
    
    # Combine them into one balanced dataset
    balanced_df = pd.concat([fraud_df, legit_df])
    
    # Shuffle the data
    balanced_df = balanced_df.sample(frac=1, random_state=42)

    X = balanced_df.drop('Class', axis=1)
    y = balanced_df['Class']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("3. Training Model (Random Forest)...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    print("4. Generating Results...")
    y_pred = model.predict(X_test)
    
    print("\n--- MODEL PERFORMANCE ---")
    print(classification_report(y_test, y_pred))
    
    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds')
    plt.title('Confusion Matrix (Balanced Data)')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.show()

if __name__ == "__main__":
    run_project()