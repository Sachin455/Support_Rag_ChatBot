# Support RAG bot

A customer support chatbot that answers only from a company's own documents, shows its source, and hands off to a human when it isn't sure. The demo shop, Himal Gear, is made up.

![Screenshot](screenshot.png)

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python seed.py                      # loads the sample documents
uvicorn app.main:app --port 8000    # open http://localhost:8000
```

The first run downloads a small embedding model. With no API key, the bot quotes the documents directly. For written answers, set `LLM_PROVIDER` and the matching key in `.env`.

## How it works

1. **Read:** PDF, DOCX, TXT, MD and saved HTML files are split by page or heading into overlapping chunks. Table rows keep their column names.
2. **Search:** BM25 keyword search and Qdrant vector search run together, merged with reciprocal rank fusion. Keywords catch codes like `HG-204`, vectors catch rephrased questions.
3. **Check:** if no chunk is a strong enough match, the LLM is never called.
4. **Answer:** Claude or OpenAI answers from the matching chunks and must cite them.
5. **Hand off:** a ticket is created when nothing matches, the model says `NOT_FOUND`, a citation is missing or invalid, the AI service fails, or the customer asks for a person.

Each company's documents, chats and tickets are filtered by company name.

## Test it

```bash
pytest                      # offline, no keys needed
python -m eval.run_eval     # 22 questions, including 6 it should refuse
```

Results with the offline keyword embedder (`EMBEDDER=hash`) and no LLM:

| Questions | Passed |
|---|---|
| Direct | 12/13 |
| Rephrased | 0/3 |
| Should hand off | 6/6 |

Rephrased questions need a semantic embedder. Run the evaluation again with `EMBEDDER=fastembed`, and adjust `MIN_COSINE` if it answers questions it should hand off.

## Limits

- A valid citation shows which source was used. It does not prove the sentence is correct.
- The company name comes from the browser, so real use needs customer login or signed widget tokens.
- Set `ADMIN_KEY` before putting it online. The demo page has no field for the key, so upload through the API or `seed.py`. There is no rate limiting.
- Scanned PDFs need OCR. Websites are added as saved HTML files, there is no crawler.
- Embedded Qdrant and SQLite suit one server process. Use a Qdrant server and PostgreSQL to scale.
