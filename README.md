# AI Engineer Core 2026

This repository contains the projects I created as part of Ed Donner's AI Agentic Core course, which I finished in July 2026. Each project has its own README with more details and instructions for running it.

## Main projects
- **[api-translator-with-rag](api-translator-with-rag)** is a chat assistant that helps with migrating from Sagemaker SDK V2 to Sagemaker SDK V3. The V3 release is too recent for older, cheaper models to know about, so the project crawls the Sagemaker docs, converts the example notebooks to Markdown, and gives them to the model as context through a vector database.
- **[lora-deployment](lora-deployment)** covers fine-tuning Llama-3.2-3B on medical flashcards and deploying it on Modal. The LoRA adapters are pushed to Hugging Face, and then loaded together with the base model in four different ways: one without quantization, and three with different methods of 4-bit quantization.

## Small ideas
The **small-ideas** directory contains small toy projects:
- **[api-translator-wo-rag](small-ideas/api-translator-wo-rag)** compares how two models with different cutoff points convert code from Sagemaker SDK V2 to V3. The older model stays with the V2 approach, while the newer one switches to the V3 classes, but costs more.
- **[gradio-primer](small-ideas/gradio-primer)** is a simple Gradio web app that answers questions about pandas, a popular data science library, in text and speech.
- **[generator](small-ideas/generator)** generates synthetic data with a small local LLM. It deliberately does not use structured outputs defined through pydantic, to see the limits of an LLM guided only by a prompt.
