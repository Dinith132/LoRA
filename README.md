# LoRA Adapter for Mistral-7B-Instruct-v0.2-GPTQ — Fine-tuned on GSM8K

![License](https://img.shields.io/badge/License-MIT-blue.svg)
![Language](https://img.shields.io/badge/Language-English-green.svg)
![Model Type](https://img.shields.io/badge/Model%20Type-LoRA%20Adapter-orange.svg)
![Base Model](https://img.shields.io/badge/Base%20Model-Mistral--7B--Instruct--v0.2--GPTQ-blue.svg)

This repository contains a lightweight **LoRA adapter** fine-tuned on the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) math word problem dataset using the quantized base model [TheBloke/Mistral-7B-Instruct-v0.2-GPTQ](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GPTQ).

🧠 The adapter improves **arithmetic reasoning capabilities** while keeping the base model untouched using **PEFT (Parameter-Efficient Fine-Tuning)**.

🛰️ **LoRA Adapter on Hugging Face**:  
👉 [Dinith132/first_lora](https://huggingface.co/Dinith132/first_lora)

## Table of Contents

- [Model Details](#model-details)
- [Features](#features)
- [Uses](#uses)
- [Bias, Risks, and Limitations](#bias-risks-and-limitations)
- [Installation](#installation)
- [How to Use](#how-to-use)
- [Dataset](#dataset)
- [Training Details](#training-details)
- [Evaluation](#evaluation)
- [Environmental Impact](#environmental-impact)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)
- [Author & Contact](#author--contact)

## Model Details

### Model Description

This is a LoRA adapter designed to enhance the capabilities of the base GPTQ quantized model [TheBloke/Mistral-7B-Instruct-v0.2-GPTQ](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GPTQ), focusing on tasks such as **causal language modeling** and **math reasoning** on datasets like [GSM8K](https://huggingface.co/datasets/openai/gsm8k).

- **Developed by:** Dinith132
- **Model type:** LoRA Adapter for Causal Language Model
- **Language(s):** English
- **License:** MIT
- **Finetuned from model:** [TheBloke/Mistral-7B-Instruct-v0.2-GPTQ](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GPTQ)

## Features

- 🛠️ **Parameter-efficient fine-tuning** with LoRA
- 🔗 **Compatible** with GPTQ quantized base model
- 📊 Fine-tuned primarily on **GSM8K** math word problem dataset
- 🚀 Easy to load and use with **Hugging Face Transformers** and **PEFT** libraries

## Uses

### Direct Use

This LoRA adapter is intended to be loaded on top of the compatible GPTQ quantized base model for enhanced performance on tasks such as **reasoning**, **question answering**, and **language generation**.

### Downstream Use

Users can further fine-tune this adapter or use it as a plug-in module for their specific tasks requiring **low-resource fine-tuning**.

### Out-of-Scope Use

This adapter should not be used standalone without the compatible base model. Due to the GPTQ quantization, **merging the adapter weights into the base model is not supported**.

## Bias, Risks, and Limitations

This model inherits biases present in the base model and training data. It may produce **biased or incorrect outputs** in some cases. Use with caution in sensitive applications.

### Recommendations

- Always **validate the model outputs** for your use case.
- Avoid deploying in **high-stakes scenarios** without human oversight.
- Continuously monitor for **harmful or biased behavior**.

## Installation

Make sure you have **Python 3.7+** and install the required packages:

```bash
pip install transformers peft
```

## How to Use

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load base quantized model
base_model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Mistral-7B-Instruct-v0.2-GPTQ",
    device_map="auto"
)

# Load tokenizer and LoRA adapter
tokenizer = AutoTokenizer.from_pretrained("Dinith132/first_lora")
model = PeftModel.from_pretrained(base_model, "Dinith132/first_lora")

# Run inference
prompt = "Alice has 20 quarters. She wants to exchange them for nickels..."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=140)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Dataset

- **Name**: GSM8K
- **Description**: A benchmark dataset for evaluating math word problem solving in large language models.
- **Format**: Problem and step-by-step natural language reasoning.

## Training Details

- **Base model**: [TheBloke/Mistral-7B-Instruct-v0.2-GPTQ](https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.2-GPTQ)
- **PEFT Method**: LoRA (Low-Rank Adaptation)
- **Framework**: Hugging Face Transformers + PEFT + BitsAndBytes
- **Precision**: 4-bit GPTQ quantization

### Hyperparameters

| Setting                | Value                |
|------------------------|----------------------|
| Learning rate          | 2e-4                 |
| Batch size             | 4                    |
| Epochs                 | 10                   |
| Optimizer              | paged_adamw_8bit     |
| Max sequence length    | 512                  |

## Evaluation

- Evaluated on subsets of **GSM8K dataset**.
- **Metric**: Accuracy on multi-step math reasoning questions.
- Adapter showed notable improvements on solving reasoning-based prompts.

## Environmental Impact

| Resource             | Value / Note          |
|----------------------|-----------------------|
| GPU Type             | NVIDIA (unspecified)  |
| Compute Time         | Approximate (unrecorded) |
| Cloud Provider       | [Info Needed]         |
| Carbon Emissions     | [To be calculated]    |

## Citation

If you use this LoRA adapter or build upon it, please cite:

```bibtex
@misc{dinith2025firstlora,
  author       = {Dinith132},
  title        = {LoRA Adapter on Mistral-7B-Instruct-v0.2-GPTQ for GSM8K},
  year         = {2025},
  url          = {https://huggingface.co/Dinith132/first_lora}
}
```

## Contributing

Feel free to open [issues](https://huggingface.co/Dinith132/first_lora/discussions) or submit pull requests for improvements, bug fixes, or new features on the [Hugging Face repository](https://huggingface.co/Dinith132/first_lora).

## License

**MIT License** — free to use, modify, and distribute with proper credit.

## Author & Contact

- **Author**: Dinith132
- **Contact**: Open an [issue](https://huggingface.co/Dinith132/first_lora/discussions) or reach out via Hugging Face.
