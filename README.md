# Machine Learning Capstone Project

This project runs one machine learning pipeline on a single dataset: loading the data, cleaning it, exploring it (EDA), encoding and scaling the features, then building and evaluating three kinds of model (**Regression**, **Classification** and **Clustering**).

## Dataset
- **Name:** Medical Cost Personal Dataset (`insurance.csv`)
- **Source:** [Kaggle – mirichoi0218/insurance](https://www.kaggle.com/datasets/mirichoi0218/insurance). The data is simulated from US Census demographics; it comes from the book *Machine Learning with R* by Brett Lantz.
- **Size:** 1,338 rows × 7 columns (1,337 after removing 1 duplicate row)
- **Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`

## Project Structure
```
ML-Capstone-Project/
├── data/
│   ├── insurance.csv            # raw data
│   └── insurance_clean.csv      # cleaned + encoded data
├── notebooks/
│   └── ML_Capstone_Project.ipynb
├── results/                     # saved plots
├── README.md
└── project_report.pdf
```

## Pipeline
1. **Cleaning:** check for missing values (none found), remove 1 duplicate row, and check for outliers with box plots.
2. **EDA:** plot the distribution of `charges`, compare charges for smokers and non-smokers, and draw a correlation heatmap.
3. **Encoding:** Label Encoding for `sex` and `smoker`; One-Hot Encoding for `region`.
4. **Scaling and Split:** `StandardScaler` fitted on the training set; 80/20 train/test split.

## Results
| Task | Model | Target | Results |
|---|---|---|---|
| Regression | Linear Regression | `charges` | MSE = 35,478,021 · RMSE = 5,956 · R² = 0.81 |
| Classification | Logistic Regression | `smoker` | Accuracy = 96.3% · Precision (smoker) = 0.92 · Recall (smoker) = 0.89 |
| Clustering | K-Means (K = 3) | — (`age`, `bmi`, `charges`) | Silhouette Score = 0.35 |

**Clusters:**
- **Cluster 0:** high cost; mostly smokers with high BMI.
- **Cluster 1:** young people with low cost.
- **Cluster 2:** older people with medium cost.

## How to Run
**Option 1: Google Colab (recommended)**
Open the notebook from the Colab link and choose **Runtime → Run all**. The dataset loads automatically.

**Option 2: Locally**
```bash
git clone https://github.com/shahdghaly25/ML-Capstone-Project.git
cd ML-Capstone-Project
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook notebooks/ML_Capstone_Project.ipynb
```

## Links
- 📄 **Project Report:** https://github.com/shahdghaly25/ML-Capstone-Project/blob/0ae08815964df797ec398bb101ca543cd41c9c93/ML_Capstone_Project_Report_Links%20(3).pdf
- 🔗 **Google Colab Notebook:**https://colab.research.google.com/drive/1vG28GaOeq9sVKy3mPl1NA7jUGr_H9QbN?usp=sharing

