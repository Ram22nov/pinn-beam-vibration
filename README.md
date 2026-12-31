# Physics-informed neural networks for beam vibration

A physics-informed neural network (PINN) learns the solution of an equation by being trained to
satisfy it, with no solution data. Here PINNs solve the vibration of a boring bar, the hollow steel
bar that holds a cutting tool. Each result is checked against the exact solution and, for the
second beam model, a finite-element code. The point is to find out what makes a PINN train well,
and where it fails.

![Exact solution, PINN and error for the first beam model](results/euler_bernoulli/vibration_fields.png)

## Results

| | Euler–Bernoulli beam | Timoshenko beam |
| --- | --- | --- |
| Physics | bending | bending, shear and rotary inertia |
| Vibration error (relative L2) | 0.033% against exact | 0.053% against finite elements |
| First natural frequency, PINN / exact | 1011.2 / 1011.2 Hz | 975.3 / 975.4 Hz |
| Tip deflection under 200 N, PINN / exact | 26.947 / 26.947 µm | 28.006 / 28.006 µm |
| Training time on a laptop CPU | 12.7 min | 14.3 min |

### What made the difference

1. **How the equations are written matters most.** In the usual form of the Timoshenko equations
   (deflection and rotation), one coefficient is 76 times larger than the others, and the PINN ends
   56% off. Rewritten in deflection and shear force, the same network with the same points and
   training budget is 0.05% off.
2. **Build in the boundary conditions.** A layer that makes the fixed end and the starting state
   hold exactly is about 9 times more accurate than adding those conditions to the loss (0.10%
   against 0.95%).
3. **Finish with L-BFGS.** Adam alone leaves a 6.2% error. Fine-tuning with L-BFGS brings it to
   0.033%.
4. **Long time windows break it.** Going from one vibration period to two raises the error from
   0.10% to 56%.

![The same PINN trained on two forms of the same equations](results/timoshenko/timoshenko_formulations.png)

*The shear-force form lies on top of the finite-element solution. The direct form drifts away.*

![Error for thirteen training setups](results/euler_bernoulli/parameter_sweep.png)

*Thirteen setups, one change at a time, with a smaller training budget than the table above.*

### Compared with finite elements

For this problem the finite-element method is the better tool: it takes 5 seconds and is within
0.001% of the exact solution. A PINN becomes interesting where a mesh is awkward or where unknown
parameters must be fitted to data. These notebooks do not test that.

## Notebooks

1. [`1_euler_bernoulli_pinn.ipynb`](1_euler_bernoulli_pinn.ipynb): exact solution, constraint
   layer, static check, vibration, and the sweep of thirteen setups (about 2.5 hours in all).
2. [`2_timoshenko_pinn.ipynb`](2_timoshenko_pinn.ipynb): exact frequencies, finite elements with
   Newmark time stepping, the PINN in shear-force form, and the direct form for comparison (about
   20 minutes). Set `QUICK_TEST = True` for a check that everything runs.

```bash
git clone https://github.com/Ram22nov/pinn-beam-vibration.git
cd pinn-beam-vibration
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # Python 3.10 to 3.13
jupyter notebook
```

## Limits

- The bar's dimensions and material are assumed, typical values (steel, 32 mm outer and 16 mm inner
  diameter, 160 mm overhang), not measurements.
- The bar starts in its first mode shape, so the motion is smooth and has one frequency. No damping
  and no cutting force during vibration.
- Each setup in the sweep was trained once. Gaps smaller than about 2 times may be luck.

## Background

I first worked on PINNs for structural dynamics at IIT Madras in 2023–24, in an industrial research
project whose code and results are not public. This repository is a new implementation from December
2026. It contains no code, data or results from that project.

## License

[MIT](LICENSE)
