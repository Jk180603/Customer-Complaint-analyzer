# Customer-Complaint-analyzer
An interactive NLP-powered dashboard that analyzes and categorizes customer complaints using unsupervised learning and sentiment analysis. This project helps businesses automatically cluster similar complaints, extract key insights, and visualize customer sentiment — all in real time.

--Features

 Automatic Complaint Clustering – Groups similar complaints using Sentence-BERT embeddings and UMAP.

 Real-Time Sentiment Analysis – Detects positive, negative, or neutral tone using Hugging Face Transformers.

 Keyword Extraction – Highlights top keywords for each cluster to understand major themes.

 Interactive Dashboard – Built with Streamlit for an intuitive, real-time interface.

 End-to-End ML Workflow – From data preprocessing → embedding generation → model deployment.

--Tech stack 

spaCy – text preprocessing & lemmatization

Sentence-Transformers (SBERT) – semantic embeddings

UMAP – dimensionality reduction for clustering

scikit-learn – Nearest Neighbors search

Hugging Face Transformers – sentiment analysis

Streamlit – interactive UI and deployment
