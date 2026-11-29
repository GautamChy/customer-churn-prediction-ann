🏦 Customer Churn Prediction using ANN (TensorFlow + Streamlit)

Predict whether a bank customer is likely to leave (churn) using an Artificial Neural Network built with TensorFlow/Keras, served through an interactive Streamlit web app.

📌 Overview

Churn modeling means predicting which customers might stop using a company's services. Spotting these customers early lets a business act (offers, support, outreach) before they leave.

This project trains a feed-forward neural network on 10,000 bank customer records and outputs a churn probability for any new customer. A probability above 0.5 means the customer is likely to churn.

✨ Features
End-to-end ML pipeline: data cleaning → encoding → scaling → ANN training → evaluation → deployment
Label Encoding (Gender) and One-Hot Encoding (Geography)
Feature standardization with StandardScaler
ANN with EarlyStopping to prevent overfitting
Saved preprocessing objects (.pkl) so predictions use the exact same transformations as training
Interactive Streamlit app for real-time predictions
📊 Dataset

Churn_Modelling.csv — 10,000 bank customers, 14 columns, no missing values.

Feature	Description
CreditScore	Customer's credit score
Geography	Country (France, Germany, Spain)
Gender	Male / Female
Age	Customer's age
Tenure	Years the customer has been with the bank
Balance	Account balance
NumOfProducts	Number of bank products used (savings, credit card, loans, etc.)
HasCrCard	Has a credit card (1 = yes, 0 = no)
IsActiveMember	Active member (1 = yes, 0 = no)
EstimatedSalary	Estimated annual salary
Exited	Target — 1 = churned, 0 = stayed

RowNumber, CustomerId and Surname are dropped since they carry no predictive value. Class balance: ~79.6% stayed, ~20.4% churned.

🧠 Model Architecture
Layer	Units	Activation	Params
Input	12 features	–	–
Dense (hidden 1)	64	ReLU	832
Dense (hidden 2)	32	ReLU	2,080
Dense (output)	1	Sigmoid	33
Total parameters: 2,945
Optimizer: Adam (learning rate = 0.01)
Loss: Binary Crossentropy
Metric: Accuracy
Callback: EarlyStopping (monitor='val_loss', patience=5, restore_best_weights=True)
Train/Test split: 80/20 (random_state=42)
📈 Results

Training stopped early at epoch 11; the best weights (epoch 6) were restored.

Metric	Value
Validation Accuracy	~86.5%
Validation Loss	0.337
📁 Project Structure
├── app.py                      # Streamlit web app
├── training.ipynb              # Data preprocessing + ANN training
├── prediction.ipynb            # Predicting churn for a single customer
├── Churn_Modelling.csv         # Dataset
├── model.h5                    # Trained ANN model
├── scaler.pkl                  # Fitted StandardScaler
├── label_encoder_gender.pkl    # Fitted LabelEncoder for Gender
├── one_hot_encoder_geo.pkl     # Fitted OneHotEncoder for Geography
├── requirements.txt            # Dependencies
└── README.md
⚙️ Installation
bash
# 1. Clone the repository
git clone https://github.com/<your-username>/customer-churn-prediction-ann.git
cd customer-churn-prediction-ann

# 2. Create and activate a conda environment (Python 3.10)
conda create -n churn python=3.10 -y
conda activate churn

# 3. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Note: The model was trained with TensorFlow 2.16.2 and scikit-learn 1.7.2. Using the same versions avoids errors when loading model.h5 and the .pkl files.

🚀 Usage
Run the Streamlit app
bash
streamlit run app.py

Open the local URL shown in the terminal (usually http://localhost:8501), enter the customer details, and the app shows the churn probability and prediction.

Retrain the model

Open training.ipynb and run all cells. This regenerates model.h5, scaler.pkl and both encoder files.

Predict in a notebook

Open prediction.ipynb. Example input:

python
input_data = {
    'CreditScore': 600, 'Geography': 'France', 'Gender': 'Male',
    'Age': 40, 'Tenure': 3, 'Balance': 60000, 'NumOfProducts': 2,
    'HasCrCard': 1, 'IsActiveMember': 1, 'EstimatedSalary': 50000
}

Output:

predicted probability of churn: 0.0278
The customer is not likely to churn
🔄 Prediction Pipeline
Encode Gender with the saved LabelEncoder
One-hot encode Geography with the saved OneHotEncoder
Combine features in the same column order used during training
Scale with the saved StandardScaler
Pass to the ANN → sigmoid output = churn probability
Probability > 0.5 → likely to churn
🛠️ Tech Stack

Python · TensorFlow / Keras · scikit-learn · Pandas · NumPy · Matplotlib · Streamlit

🔮 Future Improvements
Handle class imbalance (class weights / SMOTE)
Add precision, recall, F1 and ROC-AUC evaluation
Hyperparameter tuning (e.g. with scikeras + GridSearchCV)
Save the model in the native .keras format
Deploy to Streamlit Community Cloud
👤 Author

Your Name — GitHub · LinkedIn

⭐ If you found this project useful, consider giving it a star!

