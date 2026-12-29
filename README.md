# PDF RAG Chatbot

A Streamlit PDF chatbot with local Sentence-Transformers embeddings, FAISS retrieval, OpenAI-compatible LLM endpoints, streamed answers, and optional listen-only speech output.

## 1. Requirements

- Python 3.10 or 3.11 recommended
- Internet connection for the first embedding-model download and for the selected LLM/TTS services
- An API key for OpenRouter or your ApiNex-compatible endpoint

> The embedding model runs locally after its first download. The LLM answer generation is sent to the provider you configure. `edge-tts` uses Microsoft's online speech service; it is not offline TTS.

## 2. Setup (Windows PowerShell)

```powershell
cd path\to\pdf-rag-chat
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 3. Configure a provider

### OpenRouter
- Select **OpenRouter**.
- Paste your OpenRouter API key.
- Choose a listed free-model example or enter a custom model ID.
- The free model catalogue changes; check the current model ID and availability in your OpenRouter account.

### ApiNex / other OpenAI-compatible service
- Select **ApiNex**.
- Enter the exact API Base URL supplied by ApiNex (usually including `/v1`).
- Enter the model ID required by that service and its API key.

The ApiNex integration uses the standard OpenAI-compatible Chat Completions interface. If ApiNex uses a different API contract, its endpoint adapter will need to be changed.

## 4. Use

1. Upload a text-based PDF in the sidebar.
2. Wait for local embedding and FAISS indexing to finish.
3. Enter an API key and select the provider/model.
4. Ask a question in the chat box.
5. Enable **Read Answers Aloud** to generate an MP3 player after the answer finishes.

## 5. Notes and limitations

- Page citations are 1-based and refer to the PDF's page order.
- The chunker keeps chunks within a page so citations remain traceable. A long page may produce multiple overlapping chunks.
- Scanned/image-only PDFs need OCR before upload; this starter app does not perform OCR.
- Retrieval returns the top five semantic matches. Similarity retrieval is not a proof that the answer is present; review cited pages for important decisions.
- Temperature is set to `0.0`, but no RAG system can guarantee zero hallucinations. The strict prompt, page citations, and fallback instruction reduce risk.
- The app currently rebuilds the index when a different uploaded file name/size is detected. For production, hash the file bytes and add persistent index caching.
- API keys are held in Streamlit session state only as widget input and are not written to disk by this app. Avoid deploying with shared/public access unless you add authentication and appropriate secret management.
- Edge TTS requires network access. Speech is generated only for the final completed answer, not token-by-token.
