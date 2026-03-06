# 🏏 T20 Cricket Match Score Predictor

> Predicting final innings scores in T20 cricket matches by analyzing dynamic match factors using Machine Learning.

---

## 📌 Overview

This project builds a machine learning pipeline to estimate the likely final score of a batting team in a T20 cricket match, based on real-time match conditions and performance indicators. Three regression models — **Decision Tree**, **Linear Regression**, and a **Neural Network (MLPRegressor)** — are trained and compared to identify the most accurate predictor.

The project was developed as part of **CSE422: Artificial Intelligence** (Section 10, Group 07) at BRAC University.

**Authors:**
- Farhan Sadiq Rhythm — ID: 22201748
- Bushra Mehreen — ID: 22201405

---

## 📂 Repository Structure

```
t20-score-prediction-ml/
│
├── 07_22201748_22201405_10_CSE422_Project.ipynb   # Main Jupyter notebook
├── 07_22201748_22201405_10_CSE422_Report.pdf      # Full project report
└── README.md
```

---

## 📊 Dataset

The dataset contains match-specific data from various T20 cricket games with **13,500 data points** and the following features:

| Feature | Type | Description |
|---|---|---|
| Overs Played | Numerical | Number of overs bowled so far |
| Run Rate | Numerical | Current runs per over |
| Wickets Lost | Numerical | Wickets fallen (dropped — low correlation) |
| Opponent Strength | Numerical | Numerical rating of the opposing team |
| Home/Away | Categorical | Match venue status |
| Pitch Condition | Categorical | Balanced / Batting / Bowling pitch |
| Weather | Categorical | Cloudy / Overcast / Sunny |
| **Predicted Score** | **Target** | **Final innings score (continuous)** |

After one-hot encoding categorical variables, the feature count expanded from 9 to 11. `Match ID` and `Wickets Lost` were dropped due to near-zero correlation with the target.

---

## 🔍 Exploratory Data Analysis

Key findings from EDA:
- **Overs Played** has the strongest positive correlation with the predicted score (r = 0.81)
- **Run Rate** also shows a meaningful positive correlation (r = 0.43)
- **Opponent Strength** shows a slight negative correlation (r = -0.077)
- The predicted score distribution is right-skewed, with most scores concentrated between 50–175

---

## ⚙️ Preprocessing

- **Missing values:** None significant — no imputation required
- **Feature dropping:** `Match ID` and `Wickets Lost` removed (low predictive value)
- **Encoding:** One-hot encoding via `pd.get_dummies()` with `drop_first=True` to avoid multicollinearity
- **Scaling:** `RobustScaler` applied — uses median and IQR, making it resilient to outliers
- **Train/Test Split:** 70% training / 30% testing (random split)

---

## 🤖 Models

### 1. Decision Tree Regressor
Handles non-linear relationships well; used as a strong interpretable baseline. No extensive hyperparameter tuning required.

### 2. Linear Regression
Simple baseline model. Struggled with the complex, non-linear patterns in the data, especially under variable match conditions.

### 3. Neural Network Regressor (MLPRegressor)
Two hidden layers. Best generalization capability — effectively captured feature interactions and non-linear dependencies.

---

## 📈 Results

| Model | R² Score | MAE | MSE |
|---|---|---|---|
| Decision Tree | ~0.95 | ~12 | ~230 |
| Linear Regression | ~0.91 | ~16 | ~460 |
| **Neural Network** | **~0.99** | **~4** | **~25** |

The **Neural Network** outperformed both other models across all three metrics, making it the best-suited model for this regression task.

---

## 🧠 Key Insights

- More complex models better capture the dynamic, non-linear nature of T20 cricket scoring
- `Overs Played` and `Run Rate` are the most influential predictors
- Environmental and contextual features (pitch, weather, home/away) contribute but are secondary
- Real-time score predictions can assist commentators, coaches, and analysts in tactical decision-making

---

## 🚧 Challenges

- Encoding categorical features (pitch type, weather conditions) appropriately
- Managing outliers in the score distribution using robust scaling
- Balancing model complexity against the risk of overfitting
- Feature selection based on correlation analysis

---

## 🛠️ Tech Stack

- **Language:** Python 3
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`
- **Environment:** Jupyter Notebook

---

## 🚀 Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/RHYTHM1028/t20-score-prediction-ml.git
   cd t20-score-prediction-ml
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn jupyter
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook 07_22201748_22201405_10_CSE422_Project.ipynb
   ```

---

## 📄 License

This project was submitted for academic purposes at BRAC University. Please credit the authors if reusing any part of this work.
