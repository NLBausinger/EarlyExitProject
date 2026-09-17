# EarlyExitProject

Research question: Given a neural network with an exit protocol, to what extent does noise affect the usefulness of the early exit protocol?

## Directories

- `data/`: future datasets; currently a placeholder.
- `utils/`: future reusable utility functions; currently a placeholder.
- `config/config.txt`: planning settings, not yet consumed by code.
- [research/](research/README.md): reading list and PyTorch references.

Start with MNIST 0 versus 1 as a learning exercise; research targets are CIFAR-10 and CIFAR-100. Evaluate compute savings above a stipulated, revisitable minimum accuracy, confidence across exits, and confusion matrices as noise increases.

The `.gitkeep` files preserve empty directories in Git. Repository links use relative paths for access across machines. Dataset downloads and machine-specific paths will be decided later.

Desired utility functions: 

Add noise based on specified percentages for - 
salt and pepper
uniform noise
distortion
gaussian
bending noise
fixed pattern noise
periodic noise
... 