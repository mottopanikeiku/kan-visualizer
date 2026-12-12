# Gaussian edge-network implementation

The model puts fixed Gaussian radial basis functions (RBFs) on its edges where [Liu et al.'s KAN](https://arxiv.org/abs/2404.19756) uses B-splines, and the [MLP comparison](../results/mlp_comparison/summary.json) measures its regression error on the three demo tasks.

## Layer equation

For input coordinate `x_i` and output `j`, the signed edge contribution is

```text
edge[j,i](x_i) = scale_base * base_weight[j,i] * activation(x_i)
              + scale_rbf * rbf_scaler[j,i]
                * sum_k rbf_weight[j,i,k]
                        * exp(-(clamp(x_i, lo, hi)-grid[k])² / (2*sigma²))
output[j] = sum_i edge[j,i](x_i)
```

`grid_size` is the number of intervals, so the fixed uniform grid has `grid_size + 1` centers, and `sigma` is half the grid spacing. Only the RBF input is clamped, while the base activation, which can be SiLU, ReLU, GELU or tanh, sees the original input. Disabling the standalone scaler sets its effective value to one, and both global scale factors and every per-edge scaler are exported.

[kan_layer.py](../kan_layer.py) implements the layer and [kan_network.py](../kan_network.py) stacks layers into a network. Within the layer, `forward` uses matrix operations without keeping the intermediate edge tensors, while `edge_contributions` returns the signed per-edge values that the viewer displays.

## Training and export

```python
import torch
from kan_network import KAN
from kan_trainer import KANTrainer
from export_for_web import export_kan_for_visualization

model = KAN([2, 15, 1], grid_size=5)
trainer = KANTrainer(model, device=torch.device("cpu"), optimizer_name="Adam", lr=0.01)
x, y = trainer.create_dataset(
    lambda x: torch.sin(x[:, :1]) * torch.exp(-x[:, 1:2] ** 2),
    n_samples=1500, input_dim=2, x_range=(-2, 2),
)
trainer.train(x, y, epochs=150, batch_size=128, verbose=False)
export_kan_for_visualization(model, trainer, target_id="2d_gaussian")
```

This call writes `web/data/model.json`. The viewer lists only the three bundled filenames. To inspect this export without replacing a bundled checkpoint, copy `web/` to a scratch directory, copy `model.json` over `data/model_2d.json` **in the copy only**, then [serve the copy](#browser-deployment) in place of `web/` and select **2D Gaussian wave**.

Running [export_for_web.py](../export_for_web.py) as a script instead regenerates the bundled models with fixed CPU seeds and writes their evaluation-grid MSE to [results/demo_training.json](../results/demo_training.json). Training histories contain average batch losses. Scalar targets are converted to columns so the loss doesn't broadcast.

Exports declare `basis: gaussian_rbf`, and [model-forward.js](../web/js/model-forward.js) evaluates the coefficients, base activation, clamp and scaling directly, raising an error for any schema or activation it doesn't support. Its GELU uses an erf approximation, and the same module runs under Node for the parity tests, which allow absolute and relative error of `1e-6` against PyTorch float32.

## Display meanings

- Live inference nodes show activations and edges show signed contributions. Edge widths scale from 1 SVG unit at zero to 4 SVG units for the largest absolute contribution at the current input. Their on-screen size scales with the diagram.
- The activation-flow plot reports mean absolute activation per layer, including the input layer.
- Edge curves include both the base and RBF terms, and network-graph widths summarize the RMS across those samples.
- Targets follow the exported task identity, so the two-dimensional wave is `sin(x) * exp(-y*y)` and the interaction task is `sin(x*y) + 0.5*tanh(x-y)`.

The node and edge menus mirror clicks on the graph, and expanding **Read numerical activations and edge contributions** shows labelled tables that update with the sliders. Reduced-motion mode disables sweeps and particles while keeping the manual controls.

In the 2D Gaussian wave, hidden node `j` feeds **layer 2, input `j`, output 0**. The [branch experiment](cancellation/README.md) subtracts that edge’s value at two inputs with the same `x`. Summing those differences over selected nodes gives the change when only their `y` inputs move. The deeper interaction model mixes hidden branches again, so this shortcut does not apply there.

### Reading the edge probe

The graph and probe share the selected layer, input and output until you change models. Nodes are numbered from zero in each column. **Probe this edge** focuses the slider. Arrow keys move by `0.01`; **Home** and **End** jump to the sampled limits. Hover over a curve or a center to preview all three values. Click to set the probe to that exact input, even between hundredths.

The solid line is the exported full edge. The dashed base and dotted Gaussian term use the coefficients at the same sample positions. The three probe values are evaluated directly at the slider input, not interpolated from the lines. They are rounded separately, so the displayed sum may differ by one last digit. The diamonds below the curves mark Gaussian centers, not coefficient heights. In the shaded bands the Gaussian term uses the nearest grid boundary, but the base can still vary.

For a hidden layer the argument is the source node's activation, not a task coordinate. Moving it in isolation does not run the rest of the network. Use **Live inference** and its numerical tables to find the actual activation and contribution at a particular task input.

## Browser deployment

The static viewer needs no build step or model training, and [the Pages workflow](../.github/workflows/pages.yml) checks Python/Node behavior, comparison data, JavaScript syntax and desktop/mobile browser interactions before it deploys `web/`. To serve it locally, run this from the repository root and open `http://127.0.0.1:8002/`:

```sh
python3 -m http.server 8002 --bind 127.0.0.1 --directory web
```

Because scripts and model paths are relative, the same files also work when deployed under `/kan-visualizer/`. D3 `7.9.0` and Plotly `2.35.2` load from CDN URLs with SHA-384 integrity checks, and all inference runs in the browser.

The browser check needs Node 20+ and sandboxed Chromium. It exercises all three models at desktop and mobile widths, delayed selections, the edge probe, inference labels, training traces and reduced motion. It also runs the branch checks and opens the portable experiment:

```bash
uv run --no-project --with playwright==1.63.0 playwright install chromium
uv run --no-project --with playwright==1.63.0 python tests/pages_smoke.py
```

If Chromium is already installed elsewhere, set `KAN_CHROMIUM_PATH` to its executable for the second command. For an offline run, set `KAN_BROWSER_LIBS` to a directory containing `d3.min.js` and `plotly.min.js` matching the two integrity hashes in `web/index.html`. The check writes a report and screenshot to `_smoke/`.

## Tests and MLP comparison

The offline [branch study](cancellation/README.md) and its checks (`node --test tests/cancellation.cjs`) need only Node 20+. For the Python suite and comparison, use Python 3.13, [uv](https://docs.astral.sh/uv/) and Node. From the repository root on Linux:

```sh
uv venv --python 3.13
uv pip sync --index-strategy unsafe-best-match --python .venv/bin/python requirements.lock
.venv/bin/python test_kan.py
```

The suite compares Python and JavaScript outputs, activations and edge contributions. It also checks exported curves, optimizer behavior, regularization and checkpoint restoration, and requires a seeded training task to reduce MSE tenfold.

[compare_mlp.py](../compare_mlp.py) uses the demo architectures and training settings, and its dense MLPs have the same hidden-layer depth, linear output layers and Tanh or SiLU activations. Their widths are chosen so that parameter counts, including biases and edge scalers, differ by less than 0.3%.

For each of five seeds, all three model families receive identical uniform inputs on `[-2, 2]`, targets and minibatch orders. Adam uses the same task-specific learning rate and step budget for every model. Each run records initial and final grid metrics. Only the final iterate enters the comparison; the grid is not used for checkpoint selection or tuning.

**Seed limitation.** The recorded CPU runs restarted the data and initialization generators at the same seed. They replayed the same random stream: for example, the first 1D Gaussian coefficient equals half the first training input. Minibatch order used `seed + 10000`. The medians and paired wins describe this coupled design; they do not tell us whether independent initialization would change the ranking. For a new comparison, use and record disjoint seeds for data, initialization and order, and keep the outputs separate.

Evaluation uses 201 evenly spaced inputs in one dimension and a 31-by-31 grid in two dimensions. Per-seed files contain MSE, MAE, maximum absolute error, parameter counts, steps and hashes of the inputs and minibatch orders. The summary checks that runs are complete and paired before calculating medians and ranges.

These commands replay the original protocol and write both results and a figure. Run them in a scratch copy to preserve the recorded files.

```bash
for seed in 1729 1730 1731 1732 1733; do
  nice -n 19 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python compare_mlp.py --seed "$seed"
done
.venv/bin/python compare_mlp.py --summarize
```

The tasks are small noiseless functions with one optimizer setting each. The Gaussian centers are fixed, and the RBF branch clamps to `[-1, 1]` while inputs span `[-2, 2]`. The browser still shows its original single-seed exports, and edge width in the graph shows sampled RMS, which is not a measure of feature importance.
