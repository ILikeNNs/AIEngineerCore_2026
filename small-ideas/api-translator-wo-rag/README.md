# API translator without RAG

A small Gradio app that asks an LLM to convert code from Sagemaker SDK V2 to Sagemaker SDK V3. Its purpose is to show how much a model's knowledge cutoff matters when an API has changed recently.

You paste V2 code on the left, pick a model, and get its V3 version on the right. The app starts with a sample snippet that trains an LDA model.

## Results

| Model | Outcome |
|---|---|
| `gpt-4.1-mini` (older) | Stays with the old `Estimator` class and only renames a few arguments ([screenshot](mini4result.PNG)) |
| `gpt-5.6-luna` (newer) | Switches to the V3 `ModelTrainer` class and its config objects ([screenshot](luna56result.PNG)) |

The newer model can handle the migration, but it costs more. [api-translator-with-rag](../../api-translator-with-rag) explores the alternative: giving a cheap, older model the V3 documentation as context.

The generated code was compared by eye, not executed.

## Project structure
- `app.py` contains the Gradio UI and the call to the model
- `src/helpers.py` contains the system and user prompts
- `src/code_snippet.py` contains the sample V2 code
- `pocnotebook.ipynb` contains the original proof of concept, with the same logic in one notebook

## Running it
You need an `OPENAI_API_KEY` in a `.env` file, and the `openai`, `gradio`, `python-dotenv`, and `ipython` packages. From this directory:
```
uv run app.py
```
