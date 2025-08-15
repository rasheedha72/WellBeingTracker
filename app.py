import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="📊 Mental Health & Screen Time", layout="wide")
st.title("📱 Mental Health and Screen Time Correlation Dashboard")

uploaded_file = st.file_uploader("📁 Upload your dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("🔍 Raw Data Preview")
    st.dataframe(df.head())

    # 1️⃣ Check for Duplicates
    st.write("✅ Duplicate Rows:", df.duplicated().sum())

    # 2️⃣ Missing Data Overview
    st.write("📉 Missing Values per Column:")
    st.dataframe(df.isnull().sum())

    # 3️⃣ Data Cleaning
    df_cleaned = df.copy()

    # Replace generic or invalid values (example: zero sleep, zero stress)
    df_cleaned['Sleep_Duration'] = df_cleaned['Sleep_Duration'].replace(0, pd.NA)
    df_cleaned['Stress_Level'] = df_cleaned['Stress_Level'].replace(0, pd.NA)

    # Fill missing with mean (for numerical columns)
    for col in ['Daily_Screen_Time', 'App_Social_Media_Time', 'App_Work_Time', 'App_Entertainment_Time', 
                'Phone_Unlocks', 'Sleep_Duration', 'Well_Being_Score', 'Stress_Level', 'Mood_Rating']:
        df_cleaned[col].fillna(df_cleaned[col].mean(), inplace=True)

    # Drop remaining rows with any missing values
    df_cleaned.dropna(inplace=True)

    st.subheader("🧹 Cleaned Data Preview")
    st.dataframe(df_cleaned.head())

    st.subheader("📈 Visualizations")

    # 1️⃣ Avg Mood Rating by Binned Screen Time
    st.write("1️⃣ Avg Mood Rating by Daily Screen Time (Binned)")
    df_cleaned['Screen_Time_Bins'] = pd.cut(df_cleaned['Daily_Screen_Time'], bins=5)
    avg_mood_by_screen = df_cleaned.groupby('Screen_Time_Bins')['Mood_Rating'].mean().reset_index()

    fig1, ax1 = plt.subplots()
    sns.barplot(data=avg_mood_by_screen, x='Screen_Time_Bins', y='Mood_Rating', palette='viridis', ax=ax1)
    ax1.set_title("Avg Mood Rating by Daily Screen Time")
    ax1.set_xlabel("Daily Screen Time (binned)")
    ax1.set_ylabel("Average Mood Rating")
    plt.xticks(rotation=45)
    st.pyplot(fig1)

    # 2️⃣ Correlation Heatmap
    st.write("2️⃣ Correlation Heatmap")
    fig2, ax2 = plt.subplots()
    sns.heatmap(df_cleaned.drop(columns=['Participant_ID', 'Date', 'Screen_Time_Bins']).corr(), annot=True, cmap="coolwarm", ax=ax2)
    ax2.set_title("Correlation Between Variables")
    st.pyplot(fig2)

    # 3️⃣ Scatterplot - Screen Time vs Mood
    st.write("3️⃣ Scatterplot: Daily Screen Time vs Mood Rating")
    fig3, ax3 = plt.subplots()
    sns.scatterplot(data=df_cleaned, x='Daily_Screen_Time', y='Mood_Rating', hue='Stress_Level', palette='plasma', ax=ax3)
    ax3.set_title("Screen Time vs Mood (Color: Stress Level)")
    st.pyplot(fig3)

    # 4️⃣ Boxplot - Sleep Duration by Mood Rating
    st.write("4️⃣ Boxplot: Sleep Duration by Mood Rating Levels")
    fig4, ax4 = plt.subplots()
    sns.boxplot(data=df_cleaned, x='Mood_Rating', y='Sleep_Duration', palette='Set2', ax=ax4)
    ax4.set_title("Sleep Duration across Mood Ratings")
    st.pyplot(fig4)

    # 5️⃣ Line Plot - Well-being over Time (if Date is usable)
    try:
        df_cleaned['Date'] = pd.to_datetime(df_cleaned['Date'])
        daily_wellbeing = df_cleaned.groupby('Date')['Well_Being_Score'].mean().reset_index()
        st.write("5️⃣ Well-being Trend Over Time")
        fig5, ax5 = plt.subplots()
        sns.lineplot(data=daily_wellbeing, x='Date', y='Well_Being_Score', ax=ax5)
        ax5.set_title("Average Well-being Over Time")
        plt.xticks(rotation=45)
        st.pyplot(fig5)
    except:
        st.warning("⚠️ Could not plot time series — invalid or missing 'Date' values.")
