import json
import random
from datasets import load_dataset
from src.utils import load_config, set_seed


def download_repliqa(split="test", config="repliqa_0", n_samples=500, seed=42):
    full_dataset = load_dataset("ServiceNow/repliqa", config, split=split)
    rng = random.Random(seed)
    indices = rng.sample(range(len(full_dataset)), min(n_samples, len(full_dataset)))
    samples = []
    for i, idx in enumerate(indices):
        ex = full_dataset[idx]
        # Use the correct key – check if 'document' exists, fallback to 'document_extracted'
        context = ex.get("document", ex.get("document_extracted", ""))
        samples.append(
            {
                "id": i,
                "context": context,
                "question": ex["question"],
                "answer": ex["answer"],
            }
        )
    return samples


def main():
    config = load_config()
    set_seed(config['random_seed'])
    
    # QA
    qa_cfg = config['dataset']['qa']
    download_repliqa(qa_cfg['n_samples'], qa_cfg['split'], qa_cfg['path'], config['random_seed'])
    
    # XSum
    summ_cfg = config['dataset']['summarization']
    dataset = load_dataset("xsum", split=summ_cfg['split'])
    rng = random.Random(config['random_seed'])
    indices = rng.sample(range(len(dataset)), min(summ_cfg['n_samples'], len(dataset)))
    samples = [{"id": i, "document": dataset[idx]["document"], "summary": dataset[idx]["summary"]}
               for i, idx in enumerate(indices)]
    with open(summ_cfg['path'], 'w') as f:
        json.dump(samples, f, indent=2)

if __name__ == "__main__":
    main()
