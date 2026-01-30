# 🧑‍⚕️ Multiple Disease Prediction System Using Machine Learning

A web-based healthcare assistant application that predicts the risk of **Diabetes, Heart Disease, and Parkinson’s Disease** using trained Machine Learning models.  
The system is built with **Streamlit** and provides an interactive user interface for real-time medical risk prediction.

---

## 🚀 Project Features

- ✅ Diabetes Prediction using ML model  
- ❤️ Heart Disease Prediction  
- 🧠 Parkinson’s Disease Prediction  
- 📊 User-friendly interactive UI using Streamlit  
- 💾 Pre-trained ML models loaded using Pickle  
- 📁 Modular project structure  
- 🧪 Input validation and real-time prediction  

---

## 🛠️ Technologies Used

- Python 3.8+
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Pickle
- Streamlit Option Menu

---

## 📂 Project Structure

Multiple-Disease-Prediction-app/
│
├── main.py # Streamlit application file
│
├── training/ # training scripts
│ ├── diabetes_model.sav
│ ├── heart_model.sav
│ └── parkinson_model.sav
│
├── models/ # Saved ML models
│ ├── multiple-disease-prediction-diabetes.py
│ ├── multiple-disease-prediction-heart.py
│ └── multiple-disease-prediction-parkinsons.py
│
├── datasets/ # Training datasets (not uploaded due to size/privacy)
│ └── raw
│    ├── heart.csv
│    ├── parkinsons.csv
│    └── diabetes.csv
│
├── requirements.txt # Python dependencies
└── README.md # Project documentation

---

## 🧠 Machine Learning Models

| Disease | Algorithm Used |
|----------|----------------|
| Diabetes | SVM / ML Classifier |
| Heart Disease | ML Classification Model |
| Parkinson’s | ML Classification Model |

> The models were trained offline using real medical datasets and saved using Pickle.

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/Multiple-Disease-Prediction-app.git
cd Multiple-Disease-Prediction-app

### 2️⃣ Create Virtual  Environment (Recommended)
python -m venv venv
venv\Scripts\activate

### 3️⃣ Install Dependencies
pip install -r requirements.txt

### 4️⃣ Run the Application
streamlit run main.py

```

---

### 🖥️ How to Use

1. Open the Streamlit web interface.
2. Select a disease from the sidebar menu.
3. Enter patient medical parameters.
4. Click the Test Result button.
5. The system will display prediction results.

---

### 📊 Datasets

The datasets used for training are stored locally and not uploaded to GitHub due to size and privacy reasons.

- Common datasets used:
- Pima Indians Diabetes Dataset
- Heart Disease UCI Dataset
- Parkinson’s Disease Dataset (UCI ML Repository)

---

### ⚠️ Disclaimer

This project is for educational and research purposes only.
It is not intended for real medical diagnosis. Always consult a certified medical professional.