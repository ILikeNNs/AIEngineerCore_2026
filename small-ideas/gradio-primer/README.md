# Pandas crystal ball

A simple assistant that answers questions about the pandas library. It is a first exercise in calling LLMs from Python and putting a Gradio UI on top.

## Notebooks
- **pdcrystalball_primer.ipynb** covers the basics without a UI. It uses the OpenAI Python library to send the same question to `gpt-4.1-nano`, with a streamed response, and to a local `llama3.2` model through Ollama.
- **pdcrystalball-primer-gr.ipynb** contains the Gradio app. You type a question, choose between the nano and mini versions of `gpt-4.1`, and get the answer as text and as speech (generated with `gpt-4o-mini-tts`).

In the Gradio version, the system prompt tells the model to refuse questions that are not about pandas:
- [a relevant question](relevantquestion.PNG) about `df.assign()` gets an answer
- [an irrelevant question](irrelevantquestion.PNG) about Chopin is declined

## Running it
You need Jupyter, an `OPENAI_API_KEY` in a `.env` file, and the `openai`, `gradio`, and `python-dotenv` packages.

The first notebook also needs [Ollama](https://ollama.com) running locally with the model downloaded:
```
ollama pull llama3.2
```
Then open either notebook and run all cells. The Gradio app opens in the browser.
