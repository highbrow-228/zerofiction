# Third-party imports
import torch


# The GPU if there is one, checked once and imported everywhere
# Apart from the settings, because not every service installs torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
