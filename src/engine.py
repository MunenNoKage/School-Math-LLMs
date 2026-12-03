"""Batched text generation with transformers.

4-bit weights let a 4B model fit an 8 GB GPU. The engine takes a list of chats
and returns n replies for every chat.
"""

import time

import torch


# On Windows the driver can silently move GPU memory to RAM, which makes generation very slow.
# With a fixed limit PyTorch raises an out-of-memory error instead, and the batch is split.
GPU_MEMORY_SHARE = 0.85

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen4": "Qwen/Qwen3-4B",
    "qwen8": "Qwen/Qwen3-8B",
}


class HFEngine:
    """Batched generation with transformers (+ optional 4-bit weights and LoRA adapter)."""

    def __init__(self, model: str, quant: str = "4bit", adapter: str | None = None,
                 token_budget: int = 16000) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_SHARE)
        path = MODELS.get(model, model)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.padding_side = "left"

        quant_config = None
        if quant == "4bit":
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            quantization_config=quant_config,
            device_map="cuda:0",
        )
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.token_budget = token_budget

    def prompt_text(self, chat: list[dict], thinking: bool) -> str:
        """Chat -> prompt string with the chat template of the model."""
        return self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )

    @torch.no_grad()
    def generate(self, chats: list[list[dict]], n: int = 1, temperature: float = 0.0,
                 max_tokens: int = 1024, thinking: bool = False,
                 stop: list[str] | None = None) -> list[list[str]]:
        """Generate n replies per chat. Prompts are sorted by length to waste less padding."""
        prompts = [self.prompt_text(c, thinking) for c in chats]
        lengths = [len(self.tokenizer(p, add_special_tokens=False).input_ids) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -lengths[i])
        replies: list[list[str]] = [[] for _ in prompts]

        sampling = {"do_sample": False}
        if temperature > 0:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": 0.95}

        start, pos = time.time(), 0
        while pos < len(order):
            longest = lengths[order[pos]]
            batch_size = max(1, self.token_budget // ((longest + max_tokens) * n))
            batch = order[pos:pos + batch_size]
            pos += len(batch)

            texts = self.generate_batch([prompts[i] for i in batch], n, max_tokens, stop, sampling)
            for j, i in enumerate(batch):
                replies[i] = texts[j * n:(j + 1) * n]
            print(f"  {pos}/{len(prompts)} prompts, {time.time() - start:.0f} s", flush=True)

        return replies

    def generate_batch(self, prompts: list[str], n: int, max_tokens: int,
                       stop: list[str] | None, sampling: dict) -> list[str]:
        """One generate call; if the GPU memory is not enough, the batch is split in two."""
        try:
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                 add_special_tokens=False).to("cuda:0")
            out = self.model.generate(
                **enc,
                max_new_tokens=max_tokens,
                num_return_sequences=n,
                stop_strings=stop,
                tokenizer=self.tokenizer,
                pad_token_id=self.tokenizer.pad_token_id,
                **sampling,
            )
            return self.tokenizer.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)

        except (torch.OutOfMemoryError, torch.AcceleratorError):
            if len(prompts) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(prompts) // 2
            return (self.generate_batch(prompts[:half], n, max_tokens, stop, sampling)
                    + self.generate_batch(prompts[half:], n, max_tokens, stop, sampling))
