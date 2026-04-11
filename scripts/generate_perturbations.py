import json
import os

from src.perturbations import get_perturbation
from src.utils import load_config, set_seed


def main():
    config = load_config()
    set_seed(config["random_seed"])

    pert_cfg = config["perturbations"]
    seeds = pert_cfg["stability_seeds"]

    with open(config["dataset"]["qa"]["path"], "r") as f:
        qa_clean = json.load(f)

    with open(config["dataset"]["summarization"]["path"], "r") as f:
        xsum_clean = json.load(f)

    os.makedirs("data/perturbed", exist_ok=True)

    for pert_name in pert_cfg["types"]:
        perturbation = get_perturbation(pert_name, **pert_cfg.get(pert_name, {}))

        for seed in seeds:
            qa_perturbed = []
            for sample in qa_clean:
                perturbed_context = perturbation.apply(sample["context"], seed=seed)
                qa_perturbed.append({
                    "id": sample["id"],
                    "original_context": sample["context"],
                    "perturbed_context": perturbed_context,
                    "question": sample["question"],
                    "answer": sample["answer"],
                })

            qa_output_path = f"data/perturbed/qa_{pert_name}_seed{seed}.json"
            with open(qa_output_path, "w") as f:
                json.dump(qa_perturbed, f, indent=2)

            xsum_perturbed = []
            for sample in xsum_clean:
                perturbed_document = perturbation.apply(sample["document"], seed=seed)
                xsum_perturbed.append({
                    "id": sample["id"],
                    "original_document": sample["document"],
                    "perturbed_document": perturbed_document,
                    "summary": sample["summary"],
                })

            xsum_output_path = f"data/perturbed/xsum_{pert_name}_seed{seed}.json"
            with open(xsum_output_path, "w") as f:
                json.dump(xsum_perturbed, f, indent=2)

    manifest = {"perturbation_types": pert_cfg["types"], "seeds": seeds}
    with open("data/perturbed/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
