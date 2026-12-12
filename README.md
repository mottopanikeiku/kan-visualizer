# kan-visualizer

[Inspect a trained network](https://mottopanikeiku.github.io/kan-visualizer/) · [Try the branch experiment offline](docs/cancellation/README.md) · [Equations and training](docs/GUIDE.md)

Each edge learns a curve. Follow one edge from its Gaussian components to its signed contribution to a prediction, or ask what a group of edges can explain together.

## Can seven branches explain a 15-branch network?

The Gaussian wave `sin(x) exp(−y²)` should shrink in magnitude as `y` moves away from zero. Flip the sign of `y` instead and it should stay put. Give only the selected branches the new `y` and compare the two moves.

[![Two equal steps on the Gaussian wave. On test inputs the exploratory seven-branch patch passes the treatment limit (23.93% ≤ 25%) but leaks too much on a sign flip (10.04% > 8.76%).](docs/cancellation/contrast.svg)](docs/cancellation/README.md)

The curves show the target at `x = π/2`. The bars summarize **256 test pairs** for one checkpoint, not just the illustrated input. The seven branches were picked on discovery inputs in an exploratory search after the triple’s test result was known. This is a miss for **that selection**, not a lower bound on network size.

Open [viewer.html](docs/cancellation/viewer.html) from a local checkout and choose `web/data/model_2d.json`. Or make a self-contained copy with Node 20+, no packages or training:

```sh
node docs/cancellation/experiment.cjs --html > cancellation.html
```

Try **Joint 7**, then switch **Discovery** to **Test**. Trace a dot to see how much the other eight branches add back. [Method, controls and JSON report](docs/cancellation/README.md)

## Inspect a single edge

In the [network viewer](https://mottopanikeiku.github.io/kan-visualizer/), choose **Inspect edge → Probe this edge**. Move the argument from `1` to `2`: the dotted Gaussian term stays fixed at the grid boundary while the dashed base still changes. The probe isolates one edge. **Live inference** instead recomputes all activations and contributions at a task input.

This [KAN](https://arxiv.org/abs/2404.19756) variant uses fixed Gaussian centers rather than B-splines, as in [FastKAN](https://github.com/ZiyaoLi/fast-kan). Graph widths summarize sampled edge RMS, not feature importance. The four views also include recorded training loss for each of the three exports.

To serve the network viewer locally, open `http://127.0.0.1:8002/` after running:

```sh
python3 -m http.server 8002 --bind 127.0.0.1 --directory web
```

This viewer loads D3 and Plotly from CDNs. The branch experiment above is independent of both.

## Against plain MLPs

Median evaluation-grid MSE across five paired seeds (lower is better):

| Target | Gaussian edge | MLP Tanh | MLP SiLU |
| --- | ---: | ---: | ---: |
| `sin(3x) + 0.3 cos(10x)` | 0.032 | 0.050 | 0.052 |
| `sin(x) exp(-y²)` | 0.0018 | 0.00029 | 0.00040 |
| `sin(xy) + 0.5 tanh(x-y)` | 0.020 | 0.00069 | 0.00020 |

The Gaussian-edge model beat both MLPs on the 1D task in every seed and lost to both on each 2D task in every seed. In these [recorded runs](results/mlp_comparison/summary.json), training inputs and initial weights drew from the **same seed**, so they were not independent. These results describe those runs, not the viewer checkpoints.

[Medians and ranges](assets/mlp-comparison.svg) · [Pairing, seed limitation and reproduction](docs/GUIDE.md#tests-and-mlp-comparison) · [MIT license](LICENSE)
