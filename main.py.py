# ============================================================
#   STUDENT PERFORMANCE ANALYSIS PROJECT
#   Author  : Data Analytics Project
#   Level   : Intermediate Python
#   Libraries: pandas, numpy, matplotlib, seaborn, sklearn
# ============================================================

# ── STEP 1: INSTALL KARO (pehli baar run karne se pehle) ────
# Terminal mein likho:
#   pip install pandas numpy matplotlib seaborn scikit-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ── STEP 2: SAMPLE DATA BANANA ──────────────────────────────
# (Real project mein aap CSV file load kar sakte ho)

np.random.seed(42)
n = 200

data = {
    "Student_ID"        : range(1, n + 1),
    "Name"              : [f"Student_{i}" for i in range(1, n + 1)],
    "Gender"            : np.random.choice(["Male", "Female"], n),
    "Study_Hours_Per_Day": np.round(np.random.uniform(1, 10, n), 1),
    "Attendance_%"      : np.round(np.random.uniform(50, 100, n), 1),
    "Previous_Score"    : np.round(np.random.uniform(40, 95, n), 1),
    "Sleep_Hours"       : np.round(np.random.uniform(4, 9, n), 1),
    "Extracurricular"   : np.random.choice(["Yes", "No"], n),
    "Parent_Education"  : np.random.choice(
                            ["High School", "Graduate", "Post-Graduate"], n),
}

# Final Score formula (realistic relationship)
data["Final_Score"] = np.round(
    0.4  * data["Study_Hours_Per_Day"] * 8
    + 0.3  * np.array(data["Attendance_%"]) * 0.5
    + 0.2  * np.array(data["Previous_Score"]) * 0.4
    + np.random.normal(0, 5, n),
    1
)
data["Final_Score"] = np.clip(data["Final_Score"], 30, 100)

# Grade assign karna
def assign_grade(score):
    if score >= 85: return "A"
    elif score >= 70: return "B"
    elif score >= 55: return "C"
    elif score >= 40: return "D"
    else:            return "F"

df = pd.DataFrame(data)
df["Grade"] = df["Final_Score"].apply(assign_grade)

print("=" * 55)
print("     STUDENT PERFORMANCE ANALYSIS PROJECT")
print("=" * 55)

# ── STEP 3: BASIC EXPLORATION ───────────────────────────────
print("\n📊 Dataset ka Pehla Nazar (First 5 rows):")
print(df.head())

print("\n📐 Dataset Size:")
print(f"   Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n📈 Statistical Summary:")
print(df.describe().round(2))

print("\n❓ Missing Values:")
print(df.isnull().sum())

# ── STEP 4: DATA ANALYSIS ───────────────────────────────────
print("\n🏅 Grade Distribution:")
print(df["Grade"].value_counts())

print("\n👫 Gender-wise Average Score:")
print(df.groupby("Gender")["Final_Score"].mean().round(2))

print("\n📚 Study Hours vs Avg Final Score (binned):")
df["Study_Bin"] = pd.cut(df["Study_Hours_Per_Day"],
                          bins=[0, 3, 6, 10],
                          labels=["Low (1-3h)", "Medium (4-6h)", "High (7-10h)"])
print(df.groupby("Study_Bin")["Final_Score"].mean().round(2))

# ── STEP 5: VISUALIZATIONS ──────────────────────────────────
sns.set_theme(style="darkgrid", palette="muted")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Student Performance Analysis Dashboard",
             fontsize=18, fontweight="bold", y=1.01)

# 1. Grade Distribution (Pie)
grade_counts = df["Grade"].value_counts()
colors = ["#2ecc71","#3498db","#f39c12","#e74c3c","#9b59b6"]
axes[0, 0].pie(grade_counts, labels=grade_counts.index,
               autopct="%1.1f%%", colors=colors, startangle=140)
axes[0, 0].set_title("Grade Distribution", fontweight="bold")

# 2. Study Hours vs Final Score (Scatter)
axes[0, 1].scatter(df["Study_Hours_Per_Day"], df["Final_Score"],
                   c=df["Attendance_%"], cmap="YlOrRd", alpha=0.7, edgecolors="k", linewidths=0.3)
axes[0, 1].set_xlabel("Study Hours/Day")
axes[0, 1].set_ylabel("Final Score")
axes[0, 1].set_title("Study Hours vs Final Score\n(color = Attendance %)", fontweight="bold")

# 3. Gender-wise Score Distribution (Boxplot)
sns.boxplot(x="Gender", y="Final_Score", data=df,
            palette=["#74b9ff","#fd79a8"], ax=axes[0, 2])
axes[0, 2].set_title("Gender-wise Score Distribution", fontweight="bold")

# 4. Attendance vs Final Score (Scatter)
axes[1, 0].scatter(df["Attendance_%"], df["Final_Score"],
                   alpha=0.5, color="#6c5ce7", edgecolors="k", linewidths=0.3)
axes[1, 0].set_xlabel("Attendance %")
axes[1, 0].set_ylabel("Final Score")
axes[1, 0].set_title("Attendance vs Final Score", fontweight="bold")

# 5. Parent Education vs Score (Barplot)
sns.barplot(x="Parent_Education", y="Final_Score", data=df,
            palette="Set2", ax=axes[1, 1])
axes[1, 1].set_title("Parent Education vs Avg Score", fontweight="bold")
axes[1, 1].set_xlabel("Parent Education")

# 6. Correlation Heatmap
numeric_cols = ["Study_Hours_Per_Day","Attendance_%",
                "Previous_Score","Sleep_Hours","Final_Score"]
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[1, 2], linewidths=0.5)
axes[1, 2].set_title("Correlation Heatmap", fontweight="bold")

plt.tight_layout()
plt.savefig("student_analysis_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Dashboard chart save ho gaya: student_analysis_dashboard.png")

# ── STEP 6: ML MODEL — Score Predict Karna ──────────────────
print("\n" + "=" * 55)
print("   🤖 MACHINE LEARNING: Score Prediction (Linear Regression)")
print("=" * 55)

features = ["Study_Hours_Per_Day", "Attendance_%", "Previous_Score", "Sleep_Hours"]
X = df[features]
y = df["Final_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"\n📌 Model Accuracy (R² Score) : {r2_score(y_test, y_pred):.4f}")
print(f"📌 Mean Squared Error (MSE)  : {mean_squared_error(y_test, y_pred):.2f}")

print("\n🔢 Feature Importance (Coefficients):")
for feat, coef in zip(features, model.coef_):
    print(f"   {feat:<28} → {coef:+.4f}")

# ── STEP 7: PREDICT KARO NAYE STUDENT KA SCORE ──────────────
print("\n" + "=" * 55)
print("   🎯 NAYE STUDENT KA SCORE PREDICT KARO")
print("=" * 55)

new_student = pd.DataFrame({
    "Study_Hours_Per_Day" : [7.0],
    "Attendance_%"        : [85.0],
    "Previous_Score"      : [72.0],
    "Sleep_Hours"         : [7.0],
})

predicted_score = model.predict(new_student)[0]
predicted_grade = assign_grade(predicted_score)

print(f"\n   Input Data:")
print(f"   Study Hours/Day : 7.0")
print(f"   Attendance      : 85%")
print(f"   Previous Score  : 72")
print(f"   Sleep Hours     : 7.0")
print(f"\n   ✅ Predicted Final Score : {predicted_score:.2f}")
print(f"   ✅ Predicted Grade       : {predicted_grade}")

# ── STEP 8: INSIGHTS ────────────────────────────────────────
print("\n" + "=" * 55)
print("   📋 KEY INSIGHTS")
print("=" * 55)
print(f"   • Total Students       : {n}")
print(f"   • Average Final Score  : {df['Final_Score'].mean():.2f}")
print(f"   • Highest Score        : {df['Final_Score'].max():.2f}")
print(f"   • Lowest Score         : {df['Final_Score'].min():.2f}")
print(f"   • Most Common Grade    : {df['Grade'].mode()[0]}")
top = df.nlargest(3, "Final_Score")[["Student_ID","Final_Score","Grade"]]
print(f"\n   🏆 Top 3 Students:\n{top.to_string(index=False)}")
print("\n✅ Analysis Complete! Dashboard chart dekho → student_analysis_dashboard.png")
print("=" * 55)
