# Neural Differential Equations: Theory & Foundations

A comprehensive implementation of Neural Ordinary Differential Equations (Neural ODEs), Stochastic Differential Equations (Neural SDEs), and Physics-Informed Neural Networks (PINNs) with detailed mathematical explanations.

## 🎯 Overview

This project explores three cutting-edge approaches for integrating differential equations with deep learning:

1. **Neural ODEs** - Continuous-depth neural networks with memory-efficient training
2. **Neural SDEs** - Stochastic differential equations for uncertainty modeling
3. **PINNs** - Physics-Informed Neural Networks for solving PDEs

## 🔬 Mathematical Foundations

### Neural ODE

$$dz/dt = f_\theta(z, t)$$

where $f_\theta$ is a neural network parameterized by $\theta$.

**Key Innovation**: Adjoint method for O(1) memory backpropagation

### Neural SDE

$$dz = f(z,t)dt + g(z,t)dW$$

where:
- f(z,t): drift (deterministic)
- g(z,t): diffusion (stochastic)
- dW: Wiener process


**Key Innovation**: Reparameterization trick for gradient estimation

### PINN

Loss = MSE(PDE) + MSE(BC) + MSE(IC)

Embeds physical laws directly into loss function


## 🚀 Features

- ✅ Advanced ODE solvers (Euler, RK4, **RK45 with adaptive stepping**)
- ✅ Stochastic integration (Euler-Maruyama)
- ✅ Memory-efficient adjoint method
- ✅ Comprehensive mathematical documentation
- ✅ Multiple examples with visualizations

## 📦 Installation

```bash
pip install -r requirements.txt
```

## 🎓 Usage

### Example 1: Neural ODE for Spiral Dynamics

**What it does**: Learns continuous dynamics of a spiral system

**Expected Output**: 
- `neural_ode_results.png` - Phase space, time series, training loss

**Key Learning**: How Neural ODEs model continuous transformations

---

### Example 2: PINN for Heat Equation

**What it does**: Solves 1D heat equation without numerical simulation

**Expected Output**:
- `pinn_results.png` - Solution vs analytical, training loss

**Key Learning**: Embedding PDEs into neural network loss functions

---

### Example 3: Latent ODE for Time Series

**What it does**: Handles irregular time series with missing data

**Expected Output**:
- `latent_ode_results.png` - Predictions on irregular time series

**Key Learning**: ODEs in latent space for complex temporal data

---

## 📊 Results & Visualizations

All examples generate publication-quality plots:

| Example | Output | Key Insights |
|---------|--------|--------------|
| Neural ODE | Phase space trajectories | Continuous dynamics learning |
| PINN | PDE solution comparison | Physics-constrained learning |
| Latent ODE | Irregular time series | Handling missing data |

## 🧮 Mathematical Deep Dive

### Adjoint Method (Memory Efficiency)

Traditional backprop through ODE: **O(depth)** memory  
Adjoint method: **O(1)** memory

**How it works**:
```
Forward: Solve z(T) = z(0) + ∫₀ᵀ f(z,t)dt
Backward: Solve adjoint ODE
  da/dt = -a^T ∂f/∂z
  dL/dθ = -∫₀ᵀ a^T ∂f/∂θ dt
```

### Euler-Maruyama (SDE Integration)

```
z(t+Δt) = z(t) + f(z,t)Δt + g(z,t)√Δt·ε

where ε ~ N(0,I)
```

**Why it works**: Brownian motion has √t scaling

### RK45 Adaptive Stepping

```
Error estimate: e = ||y₅ - y₄||
Step adaptation: h_new = 0.9·h·(tol/e)^(1/5)
```

**Benefit**: Large steps in smooth regions, small steps where needed

## 🎯 When to Use Each Method

| Method | Best For | Avoid When |
|--------|----------|------------|
| Neural ODE | Long horizons, smooth dynamics | Very stiff equations |
| Neural SDE | Noisy data, uncertainty | Deterministic systems |
| PINN | Known physics, boundary problems | Pure data-driven tasks |

## 🎯 Quick Start Commands

```bash
# Setup
git clone https://github.com/dbhanuprakash233/neural-differential-equations.git 

cd neural-differential-equations

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter lab

# Open notebook:
ODE_Solvers.ipynb
```

---

## 📸 Expected Outputs

- ✅ 4 PNG files demonstrating theoretical concepts
- ✅ Mathematical insights into each method
- ✅ Foundation for understanding continuous learning

---

## 📚 References

1. Chen et al. (2018): "Neural Ordinary Differential Equations" - NeurIPS
2. Li et al. (2020): "Scalable Gradients for Stochastic DEs"
3. Raissi et al. (2019): "Physics-Informed Neural Networks"
4. Rubanova et al. (2019): "Latent ODEs for Irregular Time Series"

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional ODE solvers (BDF, LSODA)
- Higher-order SDE methods
- Multi-GPU training
- More PINN examples

## 📧 Contact

📧 **Email**: [dbhanuprakash233@gmail.com](mailto:dbhanuprakash233@gmail.com)  
🐙 **GitHub**: [@dbhanuprakash233](https://github.com/dbhanuprakash233)

---