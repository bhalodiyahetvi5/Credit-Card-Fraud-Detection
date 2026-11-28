#  Credit Card Fraud Detection System

An end-to-end Machine Learning project designed to identify fraudulent transactions with high precision and recall.

## 📌 Project Overview
Fraud detection is a classic "imbalanced data" problem. In this project, I used a dataset of over 284,000 transactions where only 0.17% were fraudulent. To solve this, I implemented **Random Under-sampling** to ensure the model could effectively learn the characteristics of fraud.

##  Tech Stack 
* **Language:** Python 3.7+
* **Libraries:** Pandas, Scikit-Learn, Matplotlib, Seaborn
* **Deployment:** Streamlit (Web Dashboard)

##  Key Features
* **Data Balancing:** Techniques used to handle the 492 fraud cases against 284,315 legitimate ones.
* **Visualization:** Includes a Confusion Matrix to evaluate True Positives and False Negatives.
* **Web UI:** A Streamlit app that provides a user-friendly interface for the model.

## 📖 How to Run
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`.
3. Download the dataset from Kaggle (`creditcard.csv`) and place it in the root folder.
4. Run the app: `streamlit run app.py`.

---
##  Project Conclusion
The Credit Card Fraud Detection system successfully identifies fraudulent transactions using a **Random Forest Classifier**. By implementing **Random Under-sampling**, we addressed the extreme class imbalance (0.17% fraud) and significantly improved the model's ability to catch fraud.

### 📈 Final Results:
* **High Recall:** The model successfully identified approximately **90%** of actual fraud cases, which is critical for minimizing financial loss.
* **High Precision:** The model maintained a **98%** precision rate, ensuring that very few legitimate customers were wrongly flagged.
* **User Interface:** The integrated **Streamlit dashboard** allows non-technical users to visualize these complex metrics through an intuitive web interface.
