import os
import json
from tqdm import tqdm
from typing import Dict, Any, Callable

def run_inference_for_condition(
    model,
    condition_name: str,
    input_file: str,
    output_file: str,
    prompt_func: Callable[[Dict[str, Any]], str],
    batch_size: int = 8,
    checkpoint_every: int = 50
) -> None:
    """
    Run inference for a single condition (e.g., clean QA, perturbed typo seed101)
    with batching and checkpointing.
    """
    # Resume from existing checkpoint
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r') as f:
                existing = json.load(f)
            print(f"Resuming {condition_name} from {len(existing)} samples.")
            start_idx = len(existing)
        except json.JSONDecodeError:
            print(f"Warning: {output_file} corrupted. Starting from scratch.")
            existing = []
            start_idx = 0
    else:
        existing = []
        start_idx = 0

    # Load input data
    with open(input_file, 'r') as f:
        data = json.load(f)

    # Prepare all prompts from start_idx onward
    prompts = [prompt_func(data[i]) for i in range(start_idx, len(data))]

    if not prompts:
        print(f"Nothing to do for {condition_name} (already completed).")
        return

    # Batch inference
    predictions = model.generate_batch(prompts, batch_size=batch_size)

    # Append results with checkpointing
    for i, pred in enumerate(predictions):
        idx = start_idx + i
        existing.append({"id": data[idx]["id"], "prediction": pred})
        if (idx + 1) % checkpoint_every == 0:
            # Atomic save to avoid corruption
            temp_file = output_file + ".tmp"
            with open(temp_file, 'w') as f:
                json.dump(existing, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_file, output_file)
            print(f"Checkpoint saved at {idx+1} samples")

    # Final save
    temp_file = output_file + ".tmp"
    with open(temp_file, 'w') as f:
        json.dump(existing, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_file, output_file)
    print(f"Finished {condition_name}")