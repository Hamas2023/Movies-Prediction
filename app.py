import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Netflix Recommender",
    page_icon="🎬",
    layout="wide"
)

# -----------------------------
# Custom CSS (Netflix Style)
# -----------------------------
st.markdown("""
<style>
body {
    background-color: #0f0f0f;
    color: white;
}
.card {
    background-color:#1c1c1c;
    padding:15px;
    border-radius:10px;
    margin-bottom:15px;
}
.title {
    color:#E50914;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Data
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('DataSet/netflix_titles.csv')  # 🔁 change if needed
    df.columns = df.columns.str.strip().str.lower()
    df.fillna("", inplace=True)
    return df

df = load_data()

# -----------------------------
# Create Combined Features (IMPORTANT)
# -----------------------------
df["combined"] = (
    df["description"] + " " +
    df["listed_in"] + " " +
    df["cast"] + " " +
    df["director"]
)

# -----------------------------
# Recommendation Model (Cached)
# -----------------------------
@st.cache_resource
def compute_similarity(data):
    tfidf = TfidfVectorizer(stop_words="english")
    tfidf_matrix = tfidf.fit_transform(data["combined"])
    return cosine_similarity(tfidf_matrix)

cosine_sim = compute_similarity(df)

# -----------------------------
# Sidebar Filters
# -----------------------------
st.sidebar.title("🎛️ Filters")

type_filter = st.sidebar.multiselect(
    "Type", df["type"].unique(), default=df["type"].unique()
)

rating_filter = st.sidebar.multiselect(
    "Rating", df["rating"].unique(), default=df["rating"].unique()
)

year_range = st.sidebar.slider(
    "Release Year",
    int(df["release_year"].min()),
    int(df["release_year"].max()),
    (2000, 2021)
)

country_filter = st.sidebar.multiselect(
    "Country",
    sorted(set(",".join(df["country"]).split(",")))
)

# -----------------------------
# Filtering Logic
# -----------------------------
filtered_df = df[
    (df["type"].isin(type_filter)) &
    (df["rating"].isin(rating_filter)) &
    (df["release_year"].between(year_range[0], year_range[1]))
]

if country_filter:
    filtered_df = filtered_df[
        filtered_df["country"].apply(
            lambda x: any(c.lower().strip() in x.lower() for c in country_filter)
        )
    ]

# -----------------------------
# Header
# -----------------------------
st.title("🎬 Netflix Recommendation System")
st.caption("Smart content discovery with ML")

# -----------------------------
# Metrics
# -----------------------------
col1, col2, col3 = st.columns(3)

col1.metric("Total Titles", len(filtered_df))
col2.metric("Movies", len(filtered_df[filtered_df["type"] == "Movie"]))
col3.metric("TV Shows", len(filtered_df[filtered_df["type"] == "TV Show"]))

# -----------------------------
# Search
# -----------------------------
search = st.text_input("🔍 Search title")

if search:
    filtered_df = filtered_df[
        filtered_df["title"].str.contains(search, case=False, na=False)
    ]

# -----------------------------
# Display Limit Control
# -----------------------------
limit = st.slider("Show Titles", 10, 100, 30)

# -----------------------------
# Show Cards
# -----------------------------
st.subheader("📺 Titles")

cols = st.columns(3)

for i, row in filtered_df.head(limit).iterrows():
    with cols[i % 3]:
        st.markdown(f"""
        <div class="card">
            <h4 class="title">{row['title']}</h4>
            <p><b>Type:</b> {row['type']}</p>
            <p><b>Year:</b> {row['release_year']}</p>
            <p><b>Rating:</b> {row['rating']}</p>
            <p>{row['description'][:100]}...</p>
        </div>
        """, unsafe_allow_html=True)

# -----------------------------
# Recommendation Section
# -----------------------------
st.subheader("🤖 Recommend Similar Content")

selected_title = st.selectbox("Select a title", df["title"].values)

def get_recommendations(title, cosine_sim):
    idx = df[df["title"] == title].index[0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:6]
    return [df.iloc[i[0]] for i in scores]

if st.button("Get Recommendations"):
    recommendations = get_recommendations(selected_title, cosine_sim)

    for rec in recommendations:
        st.markdown(f"""
        <div class="card">
            <h4 class="title">{rec['title']}</h4>
            <p>{rec['description']}</p>
        </div>
        """, unsafe_allow_html=True)

# -----------------------------
# Charts
# -----------------------------
st.subheader("📊 Insights")

col1, col2 = st.columns(2)

with col1:
    st.write("Content Type Distribution")
    st.bar_chart(df["type"].value_counts())

with col2:
    st.write("Top 10 Genres")
    genres = df["listed_in"].str.split(",", expand=True).stack()
    st.bar_chart(genres.value_counts().head(10))

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit")