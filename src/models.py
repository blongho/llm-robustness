from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from huggingface_hub import get_token
import torch

class LLMWrapper:
    def __init__(self, model_id, revision="main", temperature=0.0, max_new_tokens=200):
        self.model_id = model_id
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        # Get the Hugging Face token (from notebook_login)
        hf_token = get_token()

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16
        )

        # Tokenizer with left padding and token
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, padding_side="left", token=hf_token
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Model with token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            quantization_config=bnb_config,
            device_map="auto",
            token=hf_token,
        )
        self.model.eval()


    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to(self.model.device)
        with torch.no_grad():
            if self.temperature > 0:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id
                )
            else:
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id
                )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def generate_batch(self, prompts: list, batch_size: int = 8) -> list:
        """
        Generate responses for a list of prompts using batching.
        Returns a list of generated strings in the same order as prompts.
        """
        outputs = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i+batch_size]
            # Tokenize batch with padding and truncation
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            ).to(self.model.device)
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=(self.temperature > 0),
                    pad_token_id=self.tokenizer.pad_token_id
                )
            decoded = self.tokenizer.batch_decode(generated, skip_special_tokens=True)
            outputs.extend(decoded)
        return outputs
