# 🧠 MediPredict AI — Disease Prediction System

A machine learning web application that predicts diseases based on patient symptoms and recommends the appropriate medical specialist.

---

## 📌 Project Overview

MediPredict AI takes patient age, gender, and symptoms as input and uses a trained Random Forest model to predict the most likely disease. It also shows a confidence score and suggests the right type of doctor to consult.

---

## 📊 Dataset

| Property | Details |
|---|---|
| File | `medical_dataset_final_v2_5000.csv` |
| Rows | 5,000 |
| Features | 30 symptoms + age + gender |
| Target | Disease (22 classes) |
| Missing values | None |
| Class balance | ~227 samples per disease (balanced) |

**Diseases covered:** Allergy, Arthritis, Asthma, Bronchitis, Cancer, Cold, Dengue, Diabetes, Eczema, Flu, Food Poisoning, Gastritis, Heart Attack, Hepatitis, Hypertension, Kidney Stones, Malaria, Migraine, Pneumonia, Skin Infection, Stroke, Typhoid

---

## 🤖 Model

| Property | Details |
|---|---|
| Algorithm | Random Forest Classifier |
| Preprocessing | Standard Scaler |
| Train / Test Split | 80% / 20% (stratified, random_state=42) |
| Test Accuracy | **82.7%** |
| Class weighting | Balanced |

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/medipredict-ai.git
cd medipredict-ai
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Train the model**
```bash
python model.py
```

**4. Launch the app**
```bash
streamlit run app.py
```

---

## 📁 Project Structure

```
medipredict-ai/
│
├── app.py                              # Streamlit web app
├── model.py                            # Model training script
├── medical_dataset_final_v2_5000.csv   # Dataset
├── requirements.txt                    # Dependencies
└── README.md                           # This file
```

---

## 🛠 Tools & Libraries

- Python 3.x
- scikit-learn
- pandas
- Streamlit
- joblib

---

## ⚠️ Disclaimer

This application is built for **educational and portfolio purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment.

---

## 👩‍💻 Author

**Maryam Akhtar**  
Undergraduate Student — Aror University of Art and Heritage, Sukkur  
*AI / Machine Learning Enthusiast*
