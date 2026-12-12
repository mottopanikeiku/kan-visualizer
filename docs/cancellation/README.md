# The missing branches

**Can the same branches reproduce a change and preserve a symmetry?** On this Gaussian wave, a seven-branch patch met both limits on the inputs used to pick it. On the test split it reproduced the change within tolerance but responded too strongly to a sign flip.

![Two steps of length 1.5 on the target at x = π/2, followed by aggregate test errors. The triple misses both limits; the exploratory seven miss the sign limit.](contrast.svg)

## Try a patch

Open [viewer.html](viewer.html) **from a local checkout** and choose [web/data/model_2d.json](../../web/data/model_2d.json). The file stays in the browser. Or run these commands from the repository root with Node 20+; the resulting HTML opens offline on its own.

```sh
node docs/cancellation/experiment.cjs --html > cancellation.html
node docs/cancellation/experiment.cjs > cancellation.json
node --test tests/cancellation.cjs
```

Start on **Discovery**. Compare **Best 7** (least treatment error) with **Joint 7** (least error among the smallest sets meeting both limits). Switch to **Test** without changing the patch. Select a dot or use the input slider: the signed change from the patched branches plus the change still missing equals the full response. **None** and **All** are controls.

The viewer flags a file whose SHA-256 differs from the bundled checkpoint, even if only the formatting changed. Read the reference check alongside the patch verdict: a patch can reproduce a network that fails to follow the target.

## What moves

The target is `sin(x) exp(−y²)`. Hold `x` fixed. Both moves have length `t`:

- **Treatment, `0 → t`:** the target shrinks in magnitude. Compare the patched change with the **network’s** change.
- **Sign flip, `−t/2 → +t/2`:** the target is exactly unchanged. Measure the patched response **relative to zero**, not relative to the imperfect network.

Branch `j` contributes `gⱼ(aⱼ(x) + bⱼ(y))` to the output. Patch only `bⱼ(y)` in the selected branches. All others keep their starting values; none are pruned or zeroed. Since the last layer simply adds the 15 contributions, the patched output change is the sum of the selected before-to-after differences. Individual hidden values come from real inputs, but the mixed hidden vector need not. The [study](study.js) checks that identity against direct substitutions for the selected triple and the exploratory set on both test moves and both signs of `x`.

For each split, let `D` be the root mean square (RMS) of the full treatment changes. Sum branches **within each input** before taking the RMS, so opposite contributions can cancel.

| Score | Numerator, divided by `D` | Limit |
| --- | --- | --- |
| Treatment error | RMS of patched minus full treatment change | 25% |
| Sign leakage | RMS of patched sign-flip change | Full sign leakage + 5 percentage points |

These are diagnostic tolerances, not significance tests. The JSON’s `passesAccuracyAndLeakage` concerns the **original triple on test**. It also requires two reference checks: full treatment error against the analytic target change and full sign leakage must each be ≤20% of `D`. Those checks assess the checkpoint, not subset size.

## What was selected, and when

1. **Original search.** Rank all 455 triples on 64 discovery pairs by treatment error alone. Branches **2, 7, 11** (zero-based) won. They also had the lowest treatment error among triples on 256 test pairs, yet missed both limits. The test minimum and median in the report are diagnostics, not selection criteria.
2. **Exploratory extension.** After seeing that failure, search all **32,768** subsets on discovery, including none and all. Five branches suffice for treatment alone. Seven are needed for both *on discovery*, where just **3 of 6,435** seven-branch sets qualified. The lowest-error qualifier was **2, 4, 5, 7, 8, 11, 13**. Its test result below reuses an already inspected split.

| Test · 256 pairs | Treatment error | Sign leakage |
| --- | ---: | ---: |
| No branches patched | 100% | 0% |
| Discovery triple | 43.15% | 22.10% |
| Exploratory seven | 23.93% | 10.04% |
| All branches patched | 0% | 3.76% |
| Limit | 25% | 8.76% |

The full network’s treatment error is zero **against itself** but **4.73%** against the target change. The triple leaked 41.13% for `t ≤ 1` and 17.67% for `t > 1`, each normalized within its stratum. Only the treatment endpoint crosses the `y` grid boundary; the flip stays inside in both strata. The [Gaussian term clamps but the base does not](../GUIDE.md#layer-equation). This comparison cannot isolate a clamping effect.

## Reproduction and scope

The [checkpoint](../../web/data/model_2d.json) has SHA-256 `2d188efc5701575f3d55d151000c2c00843801fde67c0a476edd6fa3a21c1e90` ([training seed 1730](../../results/demo_training.json)). A separate generator seeded with 1729 draws `(|x|, t)` on `[0.5, 1.9)²`, discovery first. Each draw contributes both signs of `x` to the RMS, not two independent pairs. `searched` counts triples; `exploratory.searched` counts all subsets, **including** those triples. `exploratory.frontier` reports counts and choices by size on discovery only.

This is one exported network, one input range and two chosen tolerances. The seven-branch miss does not rule out other sevens. Testing a new selection needs fresh inputs; claims about stability across training need independent checkpoints. Related work: [MIB](https://proceedings.mlr.press/v267/mueller25a.html) and [Geiger et al.](https://proceedings.mlr.press/v236/geiger24a.html).
