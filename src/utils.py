mport yaml
import random
import numpy as np
import torch

def load_config(config_path="config/experiment_config.yaml"):
        with open(config_path, 'r') as f:
                    return yaml.safe_load(f)

                def set_seed(seed):
                        random.seed(seed)
                            np.random.seed(seed)
                                torch.manual_seed(seed)
                                    if torch.cuda.is_available():
                                                torch.cuda.manual_seed_all(seed)
