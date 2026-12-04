import pandas as pd
from scipy import stats

# 1. Load raw dataset
df = pd.read_csv("StudentPerformanceFactors.csv")
print(f"Raw shape: {df.shape}")
print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])

# 2. Remove impossible score (> 100) and extreme target outliers (|z| <= 3)
df = df[df["Exam_Score"] <= 100].copy()
z_scores = (df["Exam_Score"] - df["Exam_Score"].mean()) / df["Exam_Score"].std()
df = df[z_scores.abs() <= 3].reset_index(drop=True)

# 3. Mode-impute missing categorical columns
for col in ["Teacher_Quality", "Parental_Education_Level", "Distance_from_Home"]:
    df[col] = df[col].fillna(df[col].mode()[0])

# 4. Run ANOVA & Chi-square EDA checks
print("\n--- Categorical ANOVA vs Exam_Score ---")
for col in df.select_dtypes(include="object").columns:
    groups = [g["Exam_Score"].values for _, g in df.groupby(col)]
    f_stat, p_val = stats.f_oneway(*groups)
    print(f"{col:28s} | F = {f_stat:6.2f} | p = {p_val:.2e}")

chi1, p1, _, _ = stats.chi2_contingency(pd.crosstab(df["Family_Income"], df["Access_to_Resources"]))
chi2, p2, _, _ = stats.chi2_contingency(pd.crosstab(df["Motivation_Level"], df["Peer_Influence"]))
print(f"\nIndependence (Income vs Resources):   chi2={chi1:.2f}, p={p1:.4f}")
print(f"Independence (Motivation vs Peers):   chi2={chi2:.2f}, p={p2:.4f}")

# 5. Select the 12 relevant predictors + Exam_Score and export new CSV
selected_cols = [
    "Hours_Studied", "Attendance", "Previous_Scores", "Tutoring_Sessions",
    "Parental_Involvement", "Access_to_Resources", "Teacher_Quality", "Peer_Influence",
    "Family_Income", "Parental_Education_Level", "Motivation_Level", "Internet_Access",
    "Exam_Score"
]
df_new = df[selected_cols]
df_new.to_csv("StudentPerformanceFactors_12feat_clean.csv", index=False)
print(f"\nSaved StudentPerformanceFactors_12feat_clean.csv -> shape: {df_new.shape}")