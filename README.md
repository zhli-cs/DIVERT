# Beyond Feature Disruption: Boundary-Diverting Unlearnable Examples against Linear Probing

Code for NeurIPS 2026 Paper ["Beyond Feature Disruption: Boundary-Diverting Unlearnable Examples against Linear Probing"](https://openreview.net/forum?id=d2Vfrq7iSC) by Zhihao Li, Jiale Cai, Gezheng Xu, Ruiyi Fang, Hao Zheng, Ruizhi Pu, Zhong Ji, Charles Ling, Boyu Wang.

## Abstract
Unlearnable Examples (UEs) have emerged as a promising data protection strategy against unauthorized model training, which adds imperceptible perturbations into data to degrade generalization. Existing studies predominantly assume a fully trainable target model, where unlearnability is achieved by disrupting clean feature representations. However, this assumption grows increasingly unrealistic with the prevalence of pretrained models, where unauthorized users can freeze the backbone and perform linear probing, preserving discriminative representations and thereby invalidating the core mechanism of previous UEs. In this paper, we investigate this practical yet challenging linear probing setting and reveal a fundamental vulnerability. To address this, we propose DIVERT (Decision-boundary dIversion Via sEmantic-decoupled oRthogonal Targets), a novel framework that shifts the design principle from feature disruption to explicit decision boundary diversion. Our intuition is that projecting perturbed samples into a subspace orthogonal to the semantic manifold induces spurious linear separability, thereby steering the decision boundary away from original prototypes. Building on this principle, DIVERT first constructs synthetic class anchors within the semanticdecoupled subspace, then employs a cross-attention mechanism to jointly optimize these anchors while pushing perturbed samples toward them to establish spurious separability. Subsequently, it incorporates a surrogate linear head to simulate the linear probing procedure, further refining perturbations to actively divert the decision boundary. Extensive experiments demonstrate that DIVERT establishes effective unlearnability across diverse datasets and backbones.

## Requirements
- Set up a conda environment and install some prerequisite packages.
```
conda create -n your_env_name python=3.13
conda activate your_env_name
pip install -r requirements.txt
```

## Running Experiments
### Training
- Train DIVERT on CIFAR-10:
```
bash train_cifar10.sh
```

### Evaluation
- Evaluate DIVERT on CIFAR-10:
```
bash test_cifar10.sh
```

## Acknowledgement
This codebase is partially based on [EMN](https://github.com/HanxunH/Unlearnable-Examples).

## Citation
If you find our paper/code useful, please cite the following paper:
```
@inproceedings{
li2026beyond,
title={Beyond Feature Disruption: Boundary-Diverting Unlearnable Examples against Linear Probing},
author={Zhihao Li and Jiale Cai and Gezheng Xu and Ruiyi Fang and Hao Zheng and Ruizhi Pu and Zhong Ji and Charles Ling and Boyu Wang},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026}
}
``` 


