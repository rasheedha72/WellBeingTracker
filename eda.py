import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Set seaborn style
sns.set(style="whitegrid")

# Load the dataset
df = pd.read_csv("mental_health_screen_time_dataset.csv")

# 🔍 Preview data
print("\n🔹 First 5 rows:")
print(df.head())

print("\n🔹 Dataset shape:", df.shape)
print("\n🔹 Columns & data types:")
print(df.info())

# ✅ Step 1: Check for duplicates
print("\n🔹 Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()

# ✅ Step 2: Check for missing values
print("\n🔹 Missing values:\n", df.isnull().sum())

# ✅ Step 3: Replace common placeholders (if any)
df.replace(['?', 'n/a', 'N/A', 'NA'], np.nan, inplace=True)

# ✅ Step 4: Fill missing numerical data (if any) - example for Sleep_Duration
if df['Sleep_Duration'].isnull().sum() > 0:
    df['Sleep_Duration'] = df['Sleep_Duration'].fillna(df['Sleep_Duration'].mean())

# ✅ Step 5: Create derived column - High Screen Time (>= 360 minutes = 6 hrs)
df['High_Screen_Time'] = df['Daily_Screen_Time'].apply(lambda x: 'Yes' if x >= 360 else 'No')

# ==============================
# ✅ VISUALIZATIONS
# ==============================

# 1️⃣ Histogram of Daily Screen Time
plt.figure(figsize=(6, 4))
sns.histplot(df['Daily_Screen_Time'], kde=True, color='skyblue')
plt.title("Distribution of Daily Screen Time (in mins)")
plt.xlabel("Screen Time (minutes)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 2️⃣ Countplot of High vs Low Screen Time
plt.figure(figsize=(5, 4))
sns.countplot(x='High_Screen_Time', data=df, palette='Set2')
plt.title("High vs Low Screen Time Users")
plt.xlabel("High Screen Time (>= 6 hrs)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# 3️⃣ Boxplot: Sleep Duration by Screen Time Group
plt.figure(figsize=(6, 4))
sns.boxplot(x='High_Screen_Time', y='Sleep_Duration', data=df, palette='coolwarm')
plt.title("Sleep Duration by Screen Time Group")
plt.xlabel("High Screen Time")
plt.ylabel("Sleep Duration (hours)")
plt.tight_layout()
plt.show()

# 4️⃣ Heatmap: Correlation between all numerical features
plt.figure(figsize=(10, 7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='viridis')
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# 5️⃣ Pairplot: Screen Time vs Wellbeing/Mood/Stress
selected_cols = ['Daily_Screen_Time', 'Sleep_Duration', 'Well_Being_Score', 'Stress_Level', 'Mood_Rating']
sns.pairplot(df[selected_cols])
plt.suptitle("Pairplot of Mental Health Indicators", y=1.02)
plt.tight_layout()
plt.show()
