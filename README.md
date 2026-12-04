<div align="center">

# QLoRA Fine-Tuning of Mistral 7B

**One Colab experiment with 4-bit Mistral Instruct and Alpaca-cleaned**

[Training source](Finetuning_Mistral_7B_instructv0_2_4_bit.py) · [Run charts](Finetuning%20LLM%28Mistal-7B%29%20on%20Colab%20_%20Finetuning-Mistral-7B%20%E2%80%93%20Weights%20%26%20Biases.pdf) · [QLoRA notes](Qunatization%20-%20Lora.pdf)

</div>

> **Problem.** How can a Colab GPU run supervised instruction tuning on a 7-billion-parameter model?
>
> **Answer.** Load Mistral Instruct in 4-bit and train rank-16 LoRA adapters. The project formats the first 10% of Alpaca-cleaned for one training epoch, then streams responses to three example prompts.

## From instruction examples to adapters

```mermaid
flowchart LR
    A["Alpaca-cleaned<br/>first 10% of training split"] --> B["Instruction, input, response<br/>with an end-of-sequence token"]
    B --> C["Supervised fine-tuning<br/>one epoch"]
    M["Mistral 7B Instruct v0.2<br/>4-bit base and rank-16 LoRA"] --> C
    C --> D["Save adapters and tokenizer<br/>mistral_7b_lora_finetuned"]
    C --> E["Stream three sample responses<br/>using the trained model"]
    classDef model fill:#403078,stroke:#7551b4,color:#fff;
    classDef data fill:#e7e0f6,stroke:#7551b4,color:#302453;
    classDef output fill:#f9e4d4,stroke:#ba7443,color:#492512;
    class M,C model;
    class A,B data;
    class D,E output;
```

| Setting | Configured value |
| --- | --- |
| Base checkpoint | [Mistral 7B Instruct v0.2, 4-bit bitsandbytes](https://huggingface.co/unsloth/mistral-7b-instruct-v0.2-bnb-4bit) |
| Dataset | [Alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned), `train[0%:10%]` |
| Trainable adapters | Rank 16, alpha 16, dropout 0.05 across attention and feed-forward projections |
| Training | 2,048-token limit, one epoch, batch size 2, four accumulation steps |
| Optimizer | 8-bit AdamW at `2e-4`, with five warm-up steps |
| Precision | BF16 when supported, FP16 otherwise |

## What the run shows

The [checked-in Weights & Biases export](Finetuning%20LLM%28Mistal-7B%29%20on%20Colab%20_%20Finetuning-Mistral-7B%20%E2%80%93%20Weights%20%26%20Biases.pdf) records training loss, learning rate, gradient norm, global step, and epoch. It shows a Colab training run reaching one epoch. The repository does not include a held-out evaluation, a base-model comparison, or recorded speed and VRAM measurements, so the charts support a training demonstration rather than a quality or efficiency benchmark.

The example generation prompts ask about LoRA, transfer learning, and the difference between transfer learning and fine-tuning. The source streams these responses after training. The generated text and trained adapter weights are not included in the repository.

## Run in Colab

1. Select a CUDA GPU runtime and open the [training source](Finetuning_Mistral_7B_instructv0_2_4_bit.py) in a notebook. The file begins with a notebook `!pip` line. Execute installation separately if you want to run the rest as ordinary Python.
2. Install a compatible set of Unsloth, PyTorch, Transformers, Datasets, TRL, PEFT, Accelerate, and bitsandbytes. The original environment is unpinned and the script uses the older `SFTTrainer` API. Consult the [TRL guide](https://huggingface.co/docs/trl/sft_trainer) for the API supported by your installed version.
3. Run the training cells. The script downloads the base model and dataset, trains the adapters, saves them alongside the tokenizer in `mistral_7b_lora_finetuned/`, and streams the example responses on CUDA.

## References

Project and run report by Abdul Basit. For the background, see the [project notes](Qunatization%20-%20Lora.pdf) and the [QLoRA paper](https://arxiv.org/abs/2305.14314).
