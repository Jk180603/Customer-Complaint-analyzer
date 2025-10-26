import streamlit as st
import pickle
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
from transformers import pipeline

# Load saved objects
df_text = pickle.load(open('df_text.pkl', 'rb'))
embedding_2d = pickle.load(open('embedding_2d.pkl', 'rb'))
reducer = pickle.load(open('reducer.pkl', 'rb'))
cluster_keywords = pickle.load(open('cluster_keywords.pkl', 'rb'))

# Load models
nlp = spacy.load("en_core_web_sm")
model = SentenceTransformer('all-MiniLM-L6-v2')
sentiment_model = pipeline("sentiment-analysis")

# Fit NearestNeighbors
nn = NearestNeighbors(n_neighbors=3).fit(embedding_2d)

# Streamlit UI
st.title("💬 Customer Complaint Analyzer")

user_complaint = st.text_area("Enter your complaint:")

if st.button("Analyze"):
    if user_complaint.strip() == "":
        st.warning("Please enter a complaint.")
    else:
        doc = nlp(user_complaint.lower())
        clean_input = " ".join([token.lemma_ for token in doc if token.is_alpha and not token.is_stop])
        emb = model.encode([clean_input])
        input_2d = reducer.transform(emb)

        distance, idx = nn.kneighbors(input_2d)
        cluster = df_text['cluster'].iloc[idx[0][0]]

        st.subheader(f"🔹 Predicted Cluster: {cluster}")
        st.write("**Top keywords:**", cluster_keywords.get(cluster, []))

        sentiment = sentiment_model(user_complaint)[0]
        st.write("**Sentiment:**", sentiment)

        st.write("**Similar complaints:**")
        for i in idx[0][:3]:
            st.write("-", df_text['combined_text'].iloc[i])
