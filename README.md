# 🛡️ ProjectShield — IT Project Risk Intelligence Platform

## What this is
A full Streamlit application that classifies IT project risk (High / Medium / Low)
using a Random Forest model trained on **861 real software project records** from medium-sized IT companies, with 8 predictive features.

---

## Files in this package

| File | Purpose |
|------|---------|
| `newapp.py` | Main Streamlit application (all 5 pages) |
| `Software_Projects_Data_from_Medium-Sized_IT_Companies.csv` | Real IT project dataset (model training source) |
| `sample_5_projects.csv` | Sample CSV for batch analysis demo |
| `model_meta.json` | Feature names, importances, class list, accuracy |
| `requirements.txt` | Python dependencies |

> **Note:** The model is trained at runtime from the CSV — no `.pkl` files required.

---

## Local setup

```bash
pip install -r requirements.txt
streamlit run newapp.py
```
Then open http://localhost:8501

---

## Deploy to Streamlit Cloud (free)

1. Push all files to a GitHub repo (public or private)
2. Go to https://share.streamlit.io → "New app"
3. Select your repo, branch `main`, file `newapp.py`
4. Click **Deploy** — done in ~2 minutes

> **Important:** The CSV dataset file must be committed to the repo alongside `newapp.py`.

---

## App Pages

### 🏠 Home
- Hero section with value proposition
- Stats bar (861 real IT projects, model accuracy, 3 risk tiers, 4 industry domains)
- Feature cards for each platform page
- Risk tier framework overview

### 🔮 Risk Predictor
- Input form: Industry Domain, Platform type (Mobile/Desktop/Web/IoT), Schedule Variance, Team Size, Budget
- Instant risk classification with confidence % breakdown per tier
- Color-coded result card (🔴 High / 🟡 Medium / 🟢 Low)
- Recommended actions tailored to predicted tier

### 📊 Model Insights
- Feature importance ranking (all 8 features)
- Confusion matrix heatmap
- Per-class precision, recall, and F1-score
- Model architecture summary

### 📋 Batch Analysis
- Upload any CSV with the same column schema
- Scores all projects and returns a downloadable results file
- Portfolio summary (count per risk tier)
- Demo mode using `sample_5_projects.csv` if no file is uploaded

### 🤖 AI PM Assistant
- Chat interface powered by **OpenAI GPT-4o mini**
- Expert project management Q&A on risk, mitigation, and best practices
- Requires an OpenAI API key (entered in the sidebar)
- Conversation history maintained within the session

---

## Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | RandomForestClassifier |
| Estimators | 200 |
| Training records | ~689 (80%) |
| Test records | ~172 (20%) |
| Train/test split | 80/20 stratified |
| Class weighting | Balanced |

> Accuracy is calculated at runtime from the live dataset and displayed in the sidebar.

---

## Risk Tiers

| Level | Meaning |
|-------|---------|
| 🔴 High | Significant risk exposure. Patterns consistent with delays and budget overruns. Immediate mitigation required. |
| 🟡 Medium | Moderate risk profile. Some warning indicators present. Apply targeted controls and increase monitoring frequency. |
| 🟢 Low | Well-controlled project. Risk indicators are favourable. Maintain current governance and capture lessons learned. |

---

## Top Risk Drivers (Feature Importance)

The model uses 8 features drawn directly from the dataset:

| Feature | Description |
|---------|-------------|
| `Date_Difference` | Schedule variance — gap between planned and actual delivery (days) |
| `Expected Budget` | Planned project budget in USD |
| `Expected Team Size` | Number of people assigned to the project |
| `Domain` | Industry sector: E-Commerce, Healthcare, Education, or Finance |
| `Mobile` | Whether the project includes a mobile platform component (0/1) |
| `Web` | Whether the project includes a web platform component (0/1) |
| `Desktop` | Whether the project includes a desktop platform component (0/1) |
| `IoT` | Whether the project includes an IoT component (0/1) |

---

## AI PM Assistant Setup

The AI PM Assistant uses the **OpenAI API** (GPT-4o mini). To enable it:

1. Go to **platform.openai.com**
2. Sign in or create an account
3. Navigate to **API Keys** → **Create new secret key**
4. Copy the key (starts with `sk-...`) and paste it into the sidebar field in the app

> The key is never stored — it lives only in your browser session.

---

## Business Metrics to Track (Post-Launch)

- **Prediction accuracy vs. actual outcomes** (primary KPI)
- **User activation rate** (% who reach the "Predict" button)
- **Batch upload adoption** (PMO/portfolio use case traction)
- **Risk tier distribution** of analyzed projects
- **AI Assistant engagement** (messages per session)
- **User retention** at 7-day and 30-day

---

## How Risk Level is Determined

ProjectShield uses a **Random Forest Classifier** — an ensemble of 200 decision trees — to predict project risk. Here's how it works:

1. **Input**: Project attributes (domain, platforms, schedule variance, team size, budget) are fed into the model as numeric values.

2. **Voting**: Each of the 200 decision trees independently classifies the project into one of three risk tiers. The model tallies the votes across all trees.

3. **Output**: The risk tier with the most votes becomes the **predicted Risk Level**. The vote share per class is surfaced as a **confidence score** (e.g. "High: 62%, Medium: 28%, Low: 10%").

4. **Class balancing**: The model uses `class_weight="balanced"` to account for unequal class distribution in the real-world dataset, preventing bias toward the majority class.

> **Note on the dataset**: Unlike many risk models built on synthetic data, ProjectShield is trained on real software project records from medium-sized IT companies — giving predictions grounded in actual project outcomes.
