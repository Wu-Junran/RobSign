# RobSign

This repository accompanies **Information Principle Guided Structure Refinement for Robust Signed Graph Learning** (AAAI 2027). 

Junran Wu, Shangzhe Li, Yue Hou, and Ke Xu. 

Errors in edge signs can distort the information passed between nodes and degrade the performance of signed graph neural networks. Existing structure learning methods often rely on priors such as sparsity and feature smoothness, which were inherited from methods for unsigned graphs and offer limited guidance for denoising signed links. RobSign uses structural entropy to guide graph refinement and preserve informative connections while reducing noise.

## Installation

The release relies on Python 3.11, PyTorch 2.5.1, and PyTorch Geometric 2.7.0. From the repository directory, create and activate a virtual environment and install the dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-geometric==2.7.0 numpy==2.1.3 scipy==1.17.1 scikit-learn==1.8.0 numba==0.61.2
```

For GPU runs, install the PyTorch 2.5.1 wheel for your CUDA platform. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v251)

## Run a single experiment

```bash
python run_experiment.py
```


## Citation

```bibtex
@inproceedings{wu2027robsign,
  title     = {Information Principle Guided Structure Refinement for Robust Signed Graph Learning},
  author    = {Wu, Junran and Li, Shangzhe and Hou, Yue and Xu, Ke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
