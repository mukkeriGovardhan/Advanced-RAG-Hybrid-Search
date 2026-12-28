# Ask your PDF (RAG)

PDF -> chunks -> dense + BM25 search -> rank fusion -> cross-encoder rerank -> cited answer.

## Run
1. `pip install -r requirements.txt`
2. Set your Groq API key: `export GROQ_API_KEY=...` (PowerShell: `$env:GROQ_API_KEY="..."`)
3. `streamlit run app.py`
4. Evaluate with RAGAS (faithfulness, answer relevancy, context precision, context recall): `python eval.py sql_practise_book.pdf`

Set `GROQ_MODEL` to use a different model.
