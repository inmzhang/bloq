# Mixed and all-regular five-slot ladders

Both graphs have one input, three outputs and two spatial cycles. The all-regular control has the same nodes, edges and ports as Bloq’s mixed-ladder fixture. Starting at the input with its basis fixed, traverse each pipe and swap the local X and Z axes across each Hadamard edge. The assignments agree around both cycles. Expressing each cube in those local bases makes every pipe regular. Outputs p1 and p2 change basis, while p0 and p3 keep theirs. Both circuits compile natively to five entangling slots per extraction round at d = 3, 5, 7, 9, 11. [Mixed BLOG](../../bloq_test/assets/spatial_wall_stress/mixed-ladder.blog) · [Regular BLOG](regular-ladder.blog)

| Input observable | Mixed ladder | All-regular ladder | Hadamard pipes crossed on mixed ladder |
| --- | --- | --- | ---: |
| Z | L2, ZXXZ | L3, ZZZZ | 7 |
| X | L3, XIZI | L2, XIXI | 1 |

Strings give the Pauli on p0, p1, p2 and p3 in that order. The two representatives for each row follow exactly the same graph edges. We checked every generator used in the figures against the Pauli products actually emitted at the four ports for every distance. QuiZX verified the two ideal encoding maps with their declared input/output ordering and output basis changes. [Z correlation surface and error rates](../../docs/assets/experiments/ladder-comparison/input-z.png) · [X correlation surface and error rates](../../docs/assets/experiments/ladder-comparison/input-x.png)

At d = 9 and p = 0.001, ordinary MWPM recorded 413 mixed-ladder and 412 regular-ladder input-Z failures in 5,242,880 shots per circuit. Adapted BSD+MWPM recorded 50 and 77. The corresponding mixed-to-regular ratios are 1.00× (95% interval 0.80–1.25) and 0.65× (0.36–1.16). On input X the counts were 366 and 292 for ordinary MWPM, and 45 and 46 for adapted BSD+MWPM.

## Simulation

Each geometry contributed 141,647,872 independent circuit Monte Carlo shots. Each of the 55 distance/noise cells has the same shot budget on both geometries. The 11 physical error probabilities span 0.0001 to 0.01. We used Bloq’s uniform circuit noise, including idle, gate and measurement faults, with ideal boundary ports. The 134,283,264 mixed-ladder shots at d = 3 through 9 come from the per-observable ladder study. The d = 11 mixed-ladder and all five regular-ladder distances use independent streams. Both decoders receive the same physical shot within each layout.

Ordinary MWPM uses PyMatching on the strictly decomposed native detector error model. The adapted BSD+MWPM decoder conditions the weights of that native matching graph on opposite-sector evidence with ten belief-propagation iterations. It groups the matching edges produced by a single physical fault so they can share witness evidence, and enforces every native detector in the final matching. On the mixed ladder the witnesses also include the deterministic seam flags. Both decoders retain Bloq’s circuit-level Pauli feedback. The implementation and seeds are included with the counts. [Source of the BSD method](https://github.com/inmzhang/bsd-paper/tree/59faa849b79e157d804cff6da9cfe4d6936e03da)

Each point scores one logical bit. The surface rendering and the curves below it represent the same bit on that graph. Colors identify distance. Dashed open squares show ordinary MWPM, solid circles show adapted BSD+MWPM, and error bars give pointwise two-sided 95% Clopper–Pearson intervals. Open triangles give the upper endpoint for zero errors. The rate table includes the number of shots on which both decoders missed the indicated bit. Ratios divide mixed by regular error rates. Bounds divide opposite endpoints of separate 97.5% binomial intervals for conservative pointwise 95% coverage. An empty ratio means the regular ladder recorded zero errors. [Counts and rates](../../docs/assets/experiments/ladder-comparison/rates.csv) · [Mixed-to-regular ratios](../../docs/assets/experiments/ladder-comparison/ratios.csv)

At d = 9 the effective-distance fit uses the same three noise probabilities on both geometries (0.0005, 0.0007 and 0.001). This window comes from the earlier mixed-ladder confirmation. We use all pooled bit counts, fit the inverse-variance-weighted slope m of log error rate against log physical error probability, and report 2m − 1. Pointwise 95% intervals resample the paired decoder outcomes within each cell. These finite-window estimates describe decoder scaling in the sampled regime. [Fits, counts and confidence intervals](../../docs/assets/experiments/ladder-comparison/distance-9-fits.csv)

## Reproduction

Run these commands from this directory. The archive contains the native editor captures, Stim circuits, detector partitions, sampling programs, per-shard counts, and QuiZX check. NumPy, SciPy and Matplotlib suffice to reproduce the tables and figures. [Sampling archive](../../docs/assets/experiments/ladder-comparison/samples.zip)

```sh
unzip -q ../../docs/assets/experiments/ladder-comparison/samples.zip
python analyze.py
python plot.py
```

To recreate the captures, build the native editor with `cargo build --locked -p bloq_editor` in the repository root, then run `python render.py` here. Each capture selects one native stabilizer, with the same camera and three cutaway faces. Labels p0 to p3 point to the port centers.

With the Bloq Python binding and Stim installed, run `python verify.py` to recompile both circuits at each distance and check the observables, surfaces and schedules. To repeat the exact graph-map checks, run the following commands from this directory.

```sh
cargo run --locked --manifest-path samples/ideal/Cargo.toml -- regular-ladder.blog regular
cargo run --locked --manifest-path samples/ideal/Cargo.toml -- ../../bloq_test/assets/spatial_wall_stress/mixed-ladder.blog mixed
```

Sampling used Stim 1.16.0, the BSD paper's patched PyMatching 2.4.0 and BSD commit 59faa849b79e157d804cff6da9cfe4d6936e03da. Use a separate extraction of the archive to rerun sampling on Linux. Move its output counts directory aside first. In samples/regular, run `python sample.py INDEX` for indices in `range(len(jobs()))`. In samples/mixed, the corresponding entry points are `python extend.py INDEX` for d = 11 and `python replay.py INDEX` for the d = 3 through 9 sweep and confirmation runs. The latter checks each stream’s joint word counts before retaining the paired six-bit masks. The independent initial p = 0.001 samples for d = 3, 5 and 7 are in samples/mixed/shards. Each six-bit mask uses the Stim observable index as its bit position, and each joint histogram index is 64 times the ordinary mask plus the adapted decoder mask.
