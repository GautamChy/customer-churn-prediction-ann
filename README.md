# 🏦 Bank Customer Churn Prediction using Artificial Neural Networks (ANN)

An end-to-end Machine Learning project that predicts whether a bank customer is likely to leave the bank using an **Artificial Neural Network (ANN)** built with TensorFlow/Keras and deployed through an interactive **Streamlit web application**.

The application predicts the probability of customer churn based on customer information, helping banks identify potentially dissatisfied customers and take proactive retention measures.

---

## 📌 Project Overview

Customer churn is one of the major challenges faced by banking institutions. Losing existing customers can impact revenue, profitability, and long-term business growth.

This project aims to predict customer churn by developing a Feed-Forward Artificial Neural Network trained on **10,000 bank customer records**.

The model analyzes customer characteristics such as credit score, age, geography, account balance, product usage, and activity status to estimate the probability of a customer leaving the bank.

The trained model is integrated into a Streamlit application, allowing users to enter customer details and receive instant predictions.

**Key Objective:** Identify customers who are more likely to churn so that banks can take preventive actions and improve customer retention.

## ✨ Key Features

- **End-to-End ML Pipeline:** Data preprocessing, feature engineering, model training, evaluation, and deployment.
- **Data Preprocessing:** Handles categorical and numerical features using appropriate encoding and scaling techniques.
- **Categorical Encoding:** Label Encoding for Gender and One-Hot Encoding for Geography.
- **Feature Scaling:** StandardScaler ensures consistent numerical feature transformations.
- **Artificial Neural Network:** A deep learning model built using TensorFlow and Keras.
- **Early Stopping:** Prevents unnecessary training and helps reduce overfitting.
- **Model Persistence:** Saves the trained model and preprocessing objects for consistent predictions.
- **Interactive Web Application:** Streamlit interface for real-time customer churn predictions.
- **Probability-Based Prediction:** Displays the estimated churn probability and predicted customer status.

---

## 📊 Dataset Information

**Dataset:** `Churn_Modelling.csv`

The dataset contains 10,000 customer records with 14 original columns, including customer demographics, banking information, and churn status.

### Features Description

| Feature | Description |
|---|---|
| CreditScore | Customer's credit score |
| Geography | Customer's country (France, Germany, Spain) |
| Gender | Customer's gender |
| Age | Customer's age |
| Tenure | Number of years the customer has been with the bank |
| Balance | Customer's account balance |
| NumOfProducts | Number of bank products used |
| HasCrCard | Whether the customer owns a credit card (1 = Yes, 0 = No) |
| IsActiveMember | Whether the customer is an active member (1 = Yes, 0 = No) |
| EstimatedSalary | Customer's estimated annual salary |
| Exited | Target variable (1 = Churned, 0 = Retained) |

### Features Removed

The following columns were removed because they are identifiers or are not intended to be used as predictive features:

- `RowNumber`
- `CustomerId`
- `Surname`

### Target Distribution

The dataset contains an imbalanced target variable:

- **79.6%** – Customers who stayed.
- **20.4%** – Customers who exited.

---

## 🧹 Data Preprocessing

The following preprocessing steps were performed before training the ANN model:

1. Loaded the dataset using Pandas.
2. Removed unnecessary columns (`RowNumber`, `CustomerId`, and `Surname`).
3. Separated independent features (X) and the target variable (y).
4. Applied Label Encoding to the `Gender` column.
5. Applied One-Hot Encoding to the `Geography` column.
6. Split the dataset into training and testing sets using an 80:20 ratio.
7. Applied StandardScaler to standardize numerical features.
8. Saved the fitted encoders and scaler using Pickle for future predictions.

**Note:** The preprocessing objects fitted during training are reused in the Streamlit application to maintain consistency between training and inference.

---

## 🧠 Artificial Neural Network Architecture

A Feed-Forward Artificial Neural Network was developed using TensorFlow/Keras.

### Model Architecture

| Layer | Neurons | Activation | Parameters |
|---|---:|---|---:|
| Input Layer | 12 features | — | — |
| Hidden Layer 1 | 64 | ReLU | 832 |
| Hidden Layer 2 | 32 | ReLU | 2,080 |
| Output Layer | 1 | Sigmoid | 33 |
| **Total** | | | **2,945** |

### Model Configuration

| Parameter | Configuration |
|---|---|
| Framework | TensorFlow / Keras |
| Model Type | Sequential ANN |
| Optimizer | Adam |
| Learning Rate | 0.01 |
| Loss Function | Binary Crossentropy |
| Evaluation Metric | Accuracy |
| Training/Test Split | 80:20 |
| Random State | 42 |
| Early Stopping | Enabled |
| Patience | 5 |
| Restore Best Weights | True |

### Early Stopping

EarlyStopping was implemented to monitor validation loss during training.

- Monitoring metric: `val_loss`
- Patience: `5` epochs
- Best weights: Restored automatically

Training stopped at epoch 11, and the best-performing weights from epoch 6 were restored.

---

## 📈 Model Performance

The ANN achieved the following validation performance:

| Evaluation Metric | Result |
|---|---:|
| Validation Accuracy | **86.5%** |
| Validation Loss | **0.337** |
| Best Epoch | **6** |
| Training Stopped | **11** |

The results demonstrate that the neural network can learn meaningful patterns from customer data and distinguish between customers who are likely to stay and those who may leave.

*Note: Accuracy alone does not fully describe performance on an imbalanced dataset. Precision, recall, F1-score, and ROC-AUC are useful additional evaluation metrics.*

---

## 🔄 Prediction Workflow

The application follows the same preprocessing pipeline used during model training.

1. **User Input:** Collect customer details through the Streamlit interface.
2. **Gender Encoding:** Transform the Gender feature using the saved LabelEncoder.
3. **Geography Encoding:** Transform the Geography feature using the saved OneHotEncoder.
4. **Feature Combination:** Arrange the encoded features in the exact training column order.
5. **Feature Scaling:** Apply the saved StandardScaler.
6. **ANN Prediction:** Pass the processed data into the trained neural network.
7. **Probability Calculation:** Obtain the churn probability using the sigmoid output layer.
8. **Final Classification:** Apply a 0.5 classification threshold.

### Prediction Interpretation

| Churn Probability | Prediction |
|---|---|
| Greater than 0.5 | Likely to Churn |
| Less than or equal to 0.5 | Not Likely to Churn |

The application displays both the predicted probability and the corresponding customer churn classification.

---

## 🖥️ Streamlit Web Application

The trained ANN model is deployed through an interactive Streamlit application.

Users can enter customer information, including:

- Credit Score
- Geography
- Gender
- Age
- Tenure
- Account Balance
- Number of Products
- Credit Card Ownership
- Active Membership Status
- Estimated Salary

After submitting the details, the application displays the predicted churn probability and whether the customer is likely to leave the bank.

---

## 📁 Project Structure

```text
customer-churn-prediction-ann/
│
├── app.py                         # Streamlit web application
│
├── training.ipynb                 # Data preprocessing and ANN training
│
├── prediction.ipynb               # Individual customer prediction
│
├── Churn_Modelling.csv             # Dataset
│
├── model.h5                       # Trained ANN model
│
├── scaler.pkl                     # Fitted StandardScaler
│
├── label_encoder_gender.pkl       # Gender LabelEncoder
│
├── one_hot_encoder_geo.pkl        # Geography OneHotEncoder
│
├── requirements.txt               # Project dependencies
│
└── README.md                      # Project documentation
```

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/customer-churn-prediction-ann.git

cd customer-churn-prediction-ann
```

### 2. Create a Conda Environment

Python 3.10 is recommended.

```bash
conda create -n churn python=3.10 -y

conda activate churn
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

Enter the customer details and click the prediction button to view the result.

---

## 📦 Requirements

The project uses the following Python libraries:

- Python 3.10
- TensorFlow 2.16.2
- Keras
- Scikit-learn 1.7.2
- Pandas
- NumPy
- Matplotlib
- Streamlit

Install all dependencies using:

```bash
pip install -r requirements.txt
```

**Compatibility Note:** The model and preprocessing objects were developed using TensorFlow 2.16.2 and scikit-learn 1.7.2. Using compatible versions is recommended to avoid model-loading and serialization issues.

---

## 🔍 Example Prediction

The following example demonstrates how to predict churn for an individual customer.

### Input

```python
input_data = {
    'CreditScore': 600,
    'Geography': 'France',
    'Gender': 'Male',
    'Age': 40,
    'Tenure': 3,
    'Balance': 60000,
    'NumOfProducts': 2,
    'HasCrCard': 1,
    'IsActiveMember': 1,
    'EstimatedSalary': 50000
}
```

### Sample Output

```text
Predicted Probability of Churn: 0.0278

Prediction: The customer is NOT likely to churn.
```

The predicted probability of 0.0278 indicates an estimated churn probability of approximately 2.78%.

---

## 🔮 Future Improvements

Some potential improvements to make the project more robust and production-ready include:

- **Class Imbalance Handling:** Experiment with class weights, SMOTE, and other resampling techniques.
- **Advanced Evaluation:** Include Precision, Recall, F1-score, Confusion Matrix, and ROC-AUC.
- **Hyperparameter Optimization:** Experiment with different network architectures, learning rates, batch sizes, and optimizers.
- **Model Explainability:** Integrate SHAP or other explainability techniques to understand the factors influencing churn predictions.
- **Threshold Optimization:** Adjust the classification threshold based on business requirements and retention costs.
- **Model Format:** Migrate from `.h5` to the recommended native `.keras` format.
- **Cloud Deployment:** Deploy the Streamlit application using Streamlit Community Cloud or another cloud platform.
- **Monitoring:** Track model performance and prediction quality over time.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning and ANN Model |
| Scikit-learn | Data Preprocessing and Evaluation |
| Pandas | Data Manipulation |
| NumPy | Numerical Computation |
| Matplotlib | Data Visualization |
| Streamlit | Interactive Web Application |
| Pickle | Saving Preprocessing Objects |

---

## 🎯 Key Learning Outcomes

Through this project, I gained practical experience in:

- Building an end-to-end machine learning pipeline.
- Performing data preprocessing and categorical encoding.
- Implementing Artificial Neural Networks using TensorFlow/Keras.
- Applying EarlyStopping to improve model training.
- Evaluating classification models.
- Saving and loading trained models and preprocessing objects.
- Integrating machine learning models into Streamlit applications.
- Building an interactive application for real-world prediction use cases.

---

## 👨‍💻 Author

**Your Name**

- GitHub: [Your GitHub Profile](https://github.com/your-username)
- LinkedIn: [Your LinkedIn Profile](https://www.linkedin.com/in/your-profile/)

---

## ⭐ Support

If you found this project interesting or useful, please consider giving this repository a **star ⭐** on GitHub.

Your support and feedback are always appreciated!

---

*Built with Python, TensorFlow, Scikit-learn, and Streamlit.*

