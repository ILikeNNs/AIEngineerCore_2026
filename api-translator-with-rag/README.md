# APItranslator (Sagemaker SDK V2 into Sagemaker SDK V3)

A Gradio chat assistant that answers questions about migrating from Sagemaker SDK V2 to Sagemaker SDK V3.

I want to do this with an old and cheap OpenAI model, `gpt-4.1-nano`, but its cutoff point precedes the release of the V3 SDK. To get around that, the project builds a vector database out of the official V3 example notebooks, which are available online for free, and uses it as context for the model (RAG).

For the version without RAG, which compares an old and a new model directly, see [api-translator-wo-rag](../small-ideas/api-translator-wo-rag).

## How it works

**Building the knowledge base (run once)**
1. Crawl sagemaker.readthedocs.io and collect links to the V3 example notebooks.
2. Download the notebooks and convert them to Markdown.
3. Split the text into chunks of 100 words with a 50-word overlap, embed them with `text-embedding-3-large`, and store them in Chroma.

**Answering a question**
1. An LLM rewrites the question into a short search query.
2. The 20 closest chunks are fetched for both the original and the rewritten question, and the two lists are merged.
3. An LLM reranks the merged chunks, and the top 10 are kept.
4. The model returns a structured answer with three parts: general knowledge, context analysis, and the final answer.

The UI shows the conversation on the left and the retrieved chunks with their sources on the right.

## Project structure
- `app.py` contains the Gradio UI
- `helpers/crawler.py` contains a custom crawler that stays within one domain and picks up links matching a given path and suffix
- `helpers/datagenerator.py` runs the crawler, downloads the .ipynb files, and turns them into Markdown
- `helpers/ingest.py` chunks the Markdown files and ingests them into Chroma
- `helpers/answer.py` contains the LLM code: query rewriting, retrieval, reranking, and answering
- `screenshots` contains example conversations

## Running it

You need an `OPENAI_API_KEY`, either set in your shell or in a `.env` file. `ingest.py` does not load `.env` explicitly, so setting the key in the shell is the safest option for that step.

There is no requirements file yet. The code uses `gradio`, `openai`, `litellm`, `chromadb`, `pydantic`, `tenacity`, `python-dotenv`, `requests`, `beautifulsoup4`, `nbformat`, `nbconvert`, and `tqdm`. The UI is written against the Gradio 5 API.

The knowledge base and the database are not included in the repository, so they have to be built first.

**1. Download and convert the notebooks.** Output goes to the parent of the current directory, so run this from `helpers` (PowerShell):
```powershell
cd helpers
$env:PYTHONPATH = ".."
uv run python -m helpers.datagenerator
cd ..
```
This creates `downloaded_files` and `knowledge-base` in the project directory. The file name handling assumes Windows paths.

**2. Build the vector database.** Run this from the project directory; it replaces any existing collection:
```powershell
uv run helpers/ingest.py
```

**3. Start the app**, also from the project directory:
```powershell
uv run app.py
```

## Example

![Answer about hyperparameter tuning with the retrieved context](screenshots/thirdquestionwithcontext.PNG)

## Known limitations
- The notebook download can be blocked by Cloudflare. Retry later in such a case.
- The system prompt tells the model to only answer questions about Sagemaker, but it does not always obey. In [this example](screenshots/secondquestion.PNG) it answers a question about Chopin.
