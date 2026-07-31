import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import ast


st.set_page_config(
    page_title="MovieIQ",
    page_icon="🎬",
    layout="wide"
)
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}

h1 {
    color: #E50914;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    font-weight: bold;
}

div[data-testid="metric-container"] {
    border: 1px solid #ddd;
    border-radius: 10px;
    padding: 10px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    df = pd.read_csv("movies.csv")

    def extract_genre(x):
        try:
            genres = ast.literal_eval(x)
            return genres[0]["name"] if len(genres) > 0 else "Unknown"
        except:
            return "Unknown"

    df["genre_name"] = df["genres"].apply(extract_genre)
    df["success"] = (df["revenue"] > df["budget"]).astype(int)

    return df



@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


df = load_data()
model = load_model()


st.sidebar.title(" MovieIQ")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "EDA",
        "Statistics",
        "Prediction",
        "Model Performance"
    ]
)


if page == "Home":

    st.title(" MovieIQ")
    st.subheader("Movie Success Prediction Dashboard")
    st.write("""
MovieIQ is a Machine Learning web application that predicts whether a movie
will be successful based on its budget, popularity, runtime, and vote average.

This dashboard includes:
-  Exploratory Data Analysis
-  Statistical Analysis
-  Movie Success Prediction
-  Model Performance Evaluation
""")

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Movies", len(df))
    col2.metric("Successful Movies", int(df["success"].sum()))
    col3.metric("Features", df.shape[1])

    st.write("### Dataset Preview")
    st.dataframe(df.head())



    


elif page == "Statistics":

    st.title(" Statistics")

    st.markdown("## Independent T-Test Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Popularity P-value", "0.0391")
        st.success("Statistically Significant (p < 0.05)")

    with col2:
        st.metric("Vote Average P-value", "0.3011")
        st.warning("Not Statistically Significant (p > 0.05)")

    st.divider()

    st.markdown("## Chi-Square Test")

    st.metric("Genre P-value", "0.9946")
    st.warning("No significant association between Genre and Movie Success.")

    st.divider()

    st.markdown("## Interpretation")

    st.write("""
    - **Popularity** has a statistically significant relationship with movie success.
    - **Vote Average** does not show a statistically significant relationship with success.
    - **Genre** is not significantly associated with movie success based on the Chi-Square test.
    """)

elif page == "Prediction":

    st.title(" Movie Success Prediction")

    st.write("Enter the movie details below to predict whether the movie is likely to be successful.")

    # User Inputs
    budget = st.number_input(
        "Budget",
        min_value=0.0,
        value=100000000.0,
        step=1000000.0,
        format="%.2f"
    )

    popularity = st.number_input(
        "Popularity",
        min_value=0.0,
        value=50.0,
        step=1.0
    )

    runtime = st.number_input(
        "Runtime (minutes)",
        min_value=1,
        value=120
    )

    vote_average = st.slider(
        "Vote Average",
        min_value=0.0,
        max_value=10.0,
        value=6.0,
        step=0.1
    )

    if st.button("Predict"):

        input_data = pd.DataFrame({
            "budget": [budget],
            "popularity": [popularity],
            "runtime": [runtime],
            "vote_average": [vote_average]
        })

        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.success(" Prediction: This movie is likely to be Successful!")
        else:
            st.error(" Prediction: This movie is likely to be Unsuccessful.")
 
elif page == "Model Performance":

    st.title(" Model Performance")

    st.subheader("Model Evaluation Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "78.5%")
    col2.metric("Precision", "79.64%")
    col3.metric("Recall", "98.12%")

    st.divider()

    st.subheader("Confusion Matrix")

    cm = pd.DataFrame(
        [[1, 80],
         [6, 313]],
        index=["Actual: No", "Actual: Yes"],
        columns=["Predicted: No", "Predicted: Yes"]
    )

    st.dataframe(cm)

    st.divider()

    st.subheader("Classification Report")

    report = """
                  precision    recall    f1-score

    Unsuccessful      0.14       0.01       0.02
    Successful        0.80       0.98       0.88

    Accuracy                               0.79
    Macro Avg         0.47       0.50       0.45
    Weighted Avg      0.66       0.79       0.71
    """

    st.code(report)

    st.divider()

    st.subheader("Feature Importance")

    importance = pd.Series(
        [0.270826, 0.262001, 0.205857, 0.261316],
        index=[
            "Popularity",
            "Budget",
            "Runtime",
            "Vote Average"
        ]
    )

    fig, ax = plt.subplots(figsize=(8,5))

    importance.sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set_xlabel("Importance Score")

    st.pyplot(fig)

# eda dashboard
# budget vs analysis

elif page == "EDA":

    st.title(" Exploratory Data Analysis")

    # Budget vs Revenue
    st.subheader("Budget vs Revenue")

    fig, ax = plt.subplots(figsize=(10,6))
    sns.scatterplot(data=df, x="budget", y="revenue", ax=ax)
    ax.set_title("Budget vs Revenue")
    st.pyplot(fig)

    st.divider()

    # Genre Distribution
    st.subheader("Genre Distribution")

    genre_counts = df["genre_name"].value_counts()

    fig, ax = plt.subplots(figsize=(10,5))
    genre_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Genre")
    ax.set_ylabel("Movies")
    st.pyplot(fig)

    st.divider()

    # Success Rate by Genre
    st.subheader("Success Rate by Genre")

    genre_success = (
        df.groupby("genre_name")["success"]
        .mean()
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10,5))
    genre_success.plot(kind="bar", ax=ax)
    ax.set_ylabel("Success Rate")
    st.pyplot(fig)

    st.divider()

    # Popularity vs Success
    st.subheader("Popularity vs Success")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(data=df, x="success", y="popularity", ax=ax)
    ax.set_xlabel("Success (0 = No, 1 = Yes)")
    ax.set_ylabel("Popularity")
    st.pyplot(fig)

    st.divider()

    # Runtime vs Success
    st.subheader("Runtime vs Success")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(data=df, x="success", y="runtime", ax=ax)
    ax.set_xlabel("Success (0 = No, 1 = Yes)")
    ax.set_ylabel("Runtime")
    st.pyplot(fig)

    st.divider()

    # Vote Average vs Success
    st.subheader("Vote Average vs Success")

    fig, ax = plt.subplots(figsize=(8,5))
    sns.boxplot(data=df, x="success", y="vote_average", ax=ax)
    ax.set_xlabel("Success (0 = No, 1 = Yes)")
    ax.set_ylabel("Vote Average")
    st.pyplot(fig)

    st.divider()

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")

    corr = df[
        [
            "budget",
            "revenue",
            "popularity",
            "runtime",
            "vote_average",
            "success"
        ]
    ].corr()

    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)


st.markdown("---")
st.markdown(
    "<center>Developed by <b>Jeevitha Raveena</b> | MovieIQ © 2026</center>",
    unsafe_allow_html=True
)
