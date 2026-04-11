
import random
import torch

class Perturbation:
    def apply(self, text: str, seed: int = None) -> str:
        raise NotImplementedError

class TypoSwap(Perturbation):
    def __init__(self, word_swap_prob=0.05):
        self.word_swap_prob = word_swap_prob

    def apply(self, text: str, seed: int = None) -> str:
        if seed is not None:
            random.seed(seed)
        words = text.split()
        for i in range(len(words)-1):
            if random.random() < self.word_swap_prob:
                words[i], words[i+1] = words[i+1], words[i]
        return ' '.join(words)

class RandomInsert(Perturbation):
    def __init__(self, num_words=(2,3), vocab=None):
        self.num_words = num_words
        self.vocab = vocab or ["blah","xyz","randomword"]

    def apply(self, text: str, seed: int = None) -> str:
        if seed is not None:
            random.seed(seed)
        n = random.randint(self.num_words[0], self.num_words[1])
        inserts = random.choices(self.vocab, k=n)
        words = text.split()
        for w in inserts:
            pos = random.randint(0, len(words))
            words.insert(pos, w)
        return ' '.join(words)

class Paraphrase(Perturbation):
    def __init__(self, model_name="hetpandya/t5-small-quora", temperature=0.7):
        self.model_name = model_name
        self.temperature = temperature
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        if self._model is None:
            from transformers import T5ForConditionalGeneration, T5Tokenizer
            self._tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self._model = T5ForConditionalGeneration.from_pretrained(self.model_name)
            if torch.cuda.is_available():
                self._model = self._model.cuda()

    def apply(self, text: str, seed: int = None) -> str:
        self._load_model()
        if seed is not None:
            torch.manual_seed(seed)
        prefix = "paraphrase: " + text + " </s>"
        inputs = self._tokenizer(prefix, return_tensors="pt", truncation=True, max_length=512)
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        outputs = self._model.generate(
            inputs['input_ids'],
            do_sample=True,
            temperature=self.temperature,
            max_length=256,
            num_return_sequences=1,
            num_beams=1
        )
        return self._tokenizer.decode(outputs[0], skip_special_tokens=True)

def get_perturbation(name, **kwargs):
    if name == "typo_swap":
        return TypoSwap(**kwargs)
    elif name == "random_insert":
        return RandomInsert(**kwargs)
    elif name == "paraphrase":
        return Paraphrase(**kwargs)
    else:
        raise ValueError(f"Unknown perturbation: {name}")
