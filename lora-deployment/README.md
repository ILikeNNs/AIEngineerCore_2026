# Fine-tuning and deploying a medical flashcards model

This project fine-tunes Llama-3.2-3B with LoRA to answer medical flashcard questions, and then deploys it on Modal in four different ways, to compare options for quantizing and serving the base model.

## How it works
1. **Prepare the data:** clean the [medical flashcards dataset](https://huggingface.co/datasets/medalpaca/medical_meadow_medical_flashcards) and push the result to Hugging Face.
2. **Fine-tune:** train LoRA adapters on top of a 4-bit base model, and push them to Hugging Face.
3. **Quantize (AWQ variants only):** create a 4-bit base model on Modal and save it to a Modal volume.
4. **Deploy:** load the base model together with the LoRA adapters, and expose it as a POST endpoint.

## Notebooks
The notebooks were written for Google Colab and read their keys from Colab secrets (`HF_TOKEN`, `WANDB_API_KEY`).
- **EDA.ipynb** removes the 408 records with missing data (33,547 remain), looks at the distribution of text lengths to pick a maximum sequence length, and formats the records into an instruction prompt.
- **medicalfinetuning.ipynb** fine-tunes the model on a T4 instance, with the base model quantized to 4-bit with BitsAndBytes. As a showcase, it only uses 3% of the dataset (1,006 records) for 3 epochs, with a LoRA rank of 32. Training is tracked in Weights & Biases.
- **checknotebook.ipynb** loads the fine-tuned model and prompts it with 10 random questions from a part of the dataset not used in training.

## Deployment options
All of them run on a T4 GPU.

| App | Base model | Engine | Run first |
|---|---|---|---|
| `apps/app.py` | not quantized | vLLM | - |
| `apps/appawq.py` | 4-bit, AutoAWQ | vLLM | `quantizers/quantizeawq.py` |
| `apps/appcompressor.py` | 4-bit, llmcompressor | vLLM | `quantizers/quantizecompressor.py` |
| `apps/apptrpeft.py` | 4-bit, BitsAndBytes (like in the notebooks) | transformers + peft | - |

AutoAWQ is deprecated and no longer maintained; llmcompressor comes from the vLLM project and is the modern alternative.

## Running it

You need:
- a Modal account, with the Modal CLI installed and authenticated
- access to the gated `meta-llama/Llama-3.2-3B` model on Hugging Face
- a Modal secret called `huggingface-secret` containing your Hugging Face token
- your own adapters: the ones referenced in the code were pushed to a private repository, so run the fine-tuning notebook and change `LORA_ADAPTER_ID` in the app you want to deploy

For example, to deploy the llmcompressor version:
```
modal run quantizers/quantizecompressor.py
modal deploy apps/appcompressor.py
```

## Testing the endpoint
The scripts in `APItests` send a sample question to a deployed endpoint. Change `url` to your own deployment first. Which one to use depends on the request format:
- **test.py** sends the prompt as a query parameter; use it for `app.py`
- **testtrpeft.py** sends the prompt as JSON; use it for `appawq.py`, `appcompressor.py`, and `apptrpeft.py`

The first request can take several minutes, because the container has to start and load the model. In [this run](screenshots/deploymentcompressor.PNG), startup took about 4 minutes and the request itself about 3 seconds.

The `screenshots` directory shows the deployments and responses for all four versions.

## Known limitations
- `medicalfinetuning.ipynb` uses `use_bf16` without defining it. Copy the definition from the constants cell of `checknotebook.ipynb` before running it from scratch.
- The model was trained on a prompt template with instruction, input, and response sections, but the endpoints and `checknotebook.ipynb` send the bare question.
- There is no quantitative evaluation of the fine-tuned model, only example answers. It should not be used for actual medical advice.

## TO-DO
1. Refactor the notebooks to make greater use of separate 'utils' python scripts
2. Remove unnecessary and repeated code - modularize further
3. Recheck whether all functions contain docstrings with Args and Returns sections
