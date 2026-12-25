# Synthetic data generator

A Gradio app that generates synthetic casino customer records with a small LLM running locally, `microsoft/Phi-3-mini-4k-instruct` in 4-bit.

It deliberately does not use structured outputs or pydantic. The point is to see how far a model gets when the format and the rules are only described in the prompt.

## How it works
The prompt contains one example record (`helpers/example.json`) and a few rules:
- user names must be unique
- `net_profit` must equal `total_deposits` minus `total_withdrawals`
- age must be above 17
- deposits and withdrawals should not exceed 10,000

In the UI you choose the number of records (1 to 5) and then use three buttons:
1. **Generate raw text** shows the model's output as it is.
2. **Clean text** splits the output into records, tries to drop the ones with missing fields, and cuts the list to the requested number.
3. **Save the file** applies the same cleaning and writes the result to `helpers/data.jsonl`, overwriting the previous file.

## Project structure
- `app.py` loads the model and contains the Gradio UI
- `helpers/helpers.py` contains the prompt, the cleaning, and the saving code
- `helpers/example.json` contains the example record used in the prompt
- `helpers/data.jsonl` contains a sample output

## Running it
You need an NVIDIA GPU with CUDA, and the `torch`, `transformers`, `accelerate`, `bitsandbytes`, `gradio`, `huggingface_hub`, `python-dotenv`, and `ipython` packages.

The app only loads the model from the local Hugging Face cache, so download it first:
```
hf download microsoft/Phi-3-mini-4k-instruct
```
Then, from this directory:
```
uv run app.py
```

## Known limitations
- Cleaning only checks that the field names are present. The rules from the prompt, such as the `net_profit` calculation, are not verified.
- Each line of `data.jsonl` is a string containing a Python-style dictionary, not a JSON object, so it needs an extra parsing step before use.
- Output is limited to 512 new tokens, so longer responses can be cut off.
