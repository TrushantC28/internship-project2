# 🚗 Car Evaluation System using Machine Learning

> Classifying car evaluations as Unacceptable, Acceptable, Good, or Very Good using multiple ML models.

---

## 📋 Project Details

| Field | Details |
|---|---|
| **Intern ID** | CITS1939 |
| **Full Name** | Arpit Tiwari |
| **No. of Weeks** | 4 Weeks |
| **Project Name** | Car Evaluation System |
| **Project Scope** | Build and compare multiple ML classifiers to evaluate cars based on buying price, maintenance, safety, and other features |

---

## 📁 Project Structure

---

## 🧠 Models Used & Results

| Model | Accuracy |
|---|---|
| Decision Tree | 94.80% |
| Random Forest | 95.66% |
| XGBoost | 96.53% |
| Gradient Boosting | 97.69% |
| KNN | 82.08% |

✅ **Best Model: 97.69** (Highest Accuracy)

---

## ⚙️ How to Run

### 1. Clone the repository
```bash
git clone https://github.com/arpittiwari2005-prog/internship-project2.git
cd internship-project2
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate the dataset
```bash
python generate_data.py
```

### 5. Train all models
```bash
python main.py
```

### 6. Make a new prediction
```bash
python src/predict.py
```

---

## 📊 Output Graphs

| Graph | Description |
|---|---|
| `model_comparison.png` | Accuracy comparison across all models |
| `confusion_matrix.png` | Predicted vs actual classifications |
| `feature_importance.png` | Most influential features for prediction |
| `class_distribution.png` | Actual vs predicted class counts |

See the `output_images/` folder for all generated plots.

---

## 🔧 Features Used

- **Buying Price** — low, med, high, vhigh
- **Maintenance Cost** — low, med, high, vhigh
- **Number of Doors** — 2, 3, 4, 5more
- **Person Capacity** — 2, 4, more
- **Luggage Boot Size** — small, med, big
- **Safety Rating** — low, med, high

---

## 🏷️ Target Classes

| Label | Meaning |
|---|---|
| `unacc` | Unacceptable |
| `acc` | Acceptable |
| `good` | Good |
| `vgood` | Very Good |

---

## 📦 Dependencies

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
joblib
```

---

## 📸 Screenshots

See the `screenshots/` folder for:
- VS Code project structure
- Terminal training output
- Generated graph previews

---

## 📝 Documentation

This project builds a complete ML classification pipeline for car evaluation:

1. **Data Generation** — Simulates 1728 car records with realistic feature combinations including buying price, maintenance cost, doors, capacity, luggage boot size, and safety ratings.

2. **Feature Engineering** — All categorical features are ordinally encoded to preserve their natural ordering (e.g. low < med < high < vhigh).

3. **Model Training** — Trains and compares 5 models: Decision Tree, Random Forest, XGBoost, Gradient Boosting, and KNN. Best model is automatically selected based on highest accuracy.

4. **Evaluation** — Generates confusion matrix, feature importance chart, model accuracy comparison, and class distribution plots.

5. **Prediction** — The saved best model can classify any new car input into one of four evaluation categories.

---

## 👤 Author

**Arpit Tiwari**
Intern — CODTECH
GitHub: [@arpittiwari2005-prog](https://github.com/arpittiwari2005-prog)