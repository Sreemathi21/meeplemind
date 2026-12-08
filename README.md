# MeepleMind — Streamlit Community Cloud

A Streamlit conversion of the MeepleMind board-game RAG application. It preserves the original 55-game catalogue, Sentence Transformers embeddings, ChromaDB retrieval, Gemini-powered identification, and preference-based recommendations.

## Deploy
1. Push these files to a GitHub repository.
2. In Streamlit Community Cloud, choose **Create app** and select this repository.
3. Set the main file path to `streamlit_app.py`.
4. In **Advanced settings → Secrets**, add:

```toml
GEMINI_API_KEY = "your-Gemini-API-key"
```

5. Deploy. Do not commit your API key.

The embedding model and ChromaDB collection are initialized at app startup and cached for the running app. Streamlit Community Cloud's local filesystem is not permanent, so the catalogue is recreated automatically when the app restarts.
