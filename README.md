# Quantum PINNs from an Ensemble of Shallow Quantum Circuits

Code accompanying the paper *"Quantum Physics-Informed Neural Networks from an
Ensemble of Shallow Quantum Circuits"* (K. Barik et al., submitted to the
*International Journal of Theoretical Physics*).

The proposed modular QPINN represents the solution as an average of `K`
independent, shallow two-qubit circuits (blocks). Each block encodes the input
through a trainable rotation `H RZ(-(a_k · x + b_k)) H`, so the model output and
its derivatives with respect to the input are available in closed form. The
networks are trained by minimising the PDE/ODE residual plus a weighted
boundary/initial-condition loss, exactly as in a classical PINN.

## Contents

| Notebook | Problem | Models |
|---|---|---|
| `notebooks/bessel_j0.ipynb` | Bessel equation of order zero, `x u'' + u' + x u = 0` on `[0, 10]`, `u(0)=1`, `u'(0)=0`; exact solution `J0(x)` | Classical PINN (MLP, 321 parameters) and modular QPINN (`K = 100`, 300 parameters) |
| `notebooks/poisson_2d.ipynb` | 2D Poisson equation, `-Δu = 2π² sin(πx) sin(πy)` on `[0, 1]²`, `u = 0` on the boundary; exact solution `sin(πx) sin(πy)` | Classical PINN (MLP, 337 parameters) and modular QPINN (`K = 80`, 320 parameters) |

Each notebook trains both models, reports test errors (MSE, RMSE, MAE,
maximum absolute error, relative L2 error) and plots the predicted solution
and pointwise error against the exact solution.

## Training setup

* Optimiser: Adam, learning rate `0.01`, `10,000` epochs
* Collocation points resampled every epoch: `100` interior points
  (Poisson: plus `50` boundary points per side)
* Boundary/initial-condition weight: `λ = 10`
* Quantum simulation: PennyLane `default.qubit` (2 wires per block) with the
  PyTorch interface and `diff_method="backprop"`; everything runs on CPU.

## Results reported in the notebooks

| Problem | Model | Parameters | Relative L2 error |
|---|---|---|---|
| Bessel `J0` | Classical PINN | 321 | 1.38 % |
| Bessel `J0` | Modular QPINN | 300 | 0.28 % |
| 2D Poisson | Classical PINN | 337 | 0.63 % |
| 2D Poisson | Modular QPINN | 320 | 0.071 % |

Random seeds are not fixed (`torch.manual_seed` is commented out), so re-runs
give slightly different numbers. Uncomment the seed line for reproducible runs.

## Installation

Tested with Python 3.12.

```bash
git clone https://github.com/kkantacs/Quantum-Physics-Informed-Neural-Networks.git
cd Quantum-Physics-Informed-Neural-Networks
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Dependencies: PyTorch, PennyLane, NumPy, Matplotlib (and Jupyter to open the
notebooks).

## Citation

If you use this code, please cite the paper (citation details will be added
once it is published).

## License

MIT. See `LICENSE`.
