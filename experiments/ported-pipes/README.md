# Regular and Hadamard spatial pipes with two input ports

Each BLOG graph has open input ports at (0,0,0) and (1,0,0). Temporal pipes end at two adjacent cubes at z=1, joined along +x. The left cube is ZXZ in both graphs. The right cube is ZXZ for the regular pipe and XZX for the Hadamard pipe, which exchanges the boundary bases. The two translucent gray blocks at the base of each editor rendering are the open ports. The glTF files are the exported meshes.

Both commuting logical parities are sampled in each circuit execution. In left-to-right port order they are XX and ZZ for the regular pipe, XZ and ZX for the Hadamard pipe. “X” and “Z” in the data refer to the left port. A word failure counts a shot once when either or both predictions disagree with the two Stim observable flips. The rate is per complete circuit.

## Findings

At d = 11 and p = 0.001, each circuit and decoder contributed 268,435,456 shots. Counts below include every failure of the indicated observable, including shots on which both observables failed.

| Schedule | Ordinary MWPM X | BSD+MWPM X | Ordinary MWPM Z | BSD+MWPM Z |
| --- | ---: | ---: | ---: | ---: |
| Regular, four slots | 47 | 4 | 622 | 49 |
| Regular, five slots | 135 | 14 | 2,059 | 165 |
| Hadamard, five slots | 197 | 8 | 2,822 | 186 |

At equal depth, the Hadamard-to-regular Z error-rate ratio is 1.37× (conservative pointwise 95% interval 1.25–1.50) with ordinary MWPM and 1.13× (0.80–1.59) with BSD+MWPM. The corresponding X ratios are 1.46× (1.02–2.09) and 0.57× (0.12–2.44). At p = 0.003, the Z ratios are 1.35× (1.21–1.50) and 0.95× (0.72–1.26). Both the extraction schedule and the decoder affect the measured cost of a straight spatial Hadamard.

## Circuit feedback and decoding

On a two-data seam branch, a hook can put the same Pauli on two neighboring data sites along a logical string. The uncomputed branch ancilla's Z readout controls an X or Z frame update on the last site touched. Bloq propagates the update into the subsequent syndrome and logical parities. Ordinary MWPM sees those corrected parities using the native detector graph. For both open-port observables the shortest undetected logical chain in this graph has exactly d edges at d = 3, 5, 7, 9, 11. At d = 9, removing just the record-controlled Pauli gates changes the ZX length from nine to five while XZ stays at nine. Graph length counts matching edges. The plots measure the probability that a decoder returns the wrong parity. [Per-observable graph distances](../../docs/assets/experiments/ported-pipes/feedback-distance.csv)

The all-flag spatial Hadamard of Gilad Kishony and Austin Fowler, as used in BSD Appendix B, supplies seam flags to the decoder and omits Bloq's flag-controlled last-site Pauli update. In that circuit ordinary matching can use shortcuts when it decomposes correlated flag events. Under interface-only noise at d = 9, Appendix B finds an effective distance near five for ordinary MWPM and 9.50 for BSD+MWPM. The latter uses the flags to condition matching weights. [Kishony and Fowler](https://arxiv.org/abs/2602.09099) · [Appendix B](https://arxiv.org/html/2612.01694v1#A2)

The experiment uses the Bloq PR #65 compiler at 51116760c8bd5176f865a5dc1d4d9eba6cedd4be, two ideal open-port boundaries, and the default segmented emitter with uniform circuit and idle noise (`compile_to_stim(..., noise=p)`). Supported gates, idles, resets, and physical readouts are noisy throughout the construction. Appendix B of the BSD paper used interface-only noise on a different circuit family. [PR #65](https://github.com/inmzhang/bloq/pull/65) · [BSD paper and Appendix B](https://arxiv.org/html/2612.01694v1)

Bloq applies frame updates controlled by uncomputed seam ancillas. For Hadamard BSD+MWPM, each Z measurement of these ancillas is also declared as a one-record detector. The number of extra flag detectors is 15, 35, 70, 117, and 176 in order of increasing distance. These additions leave the gates, feedback, noise, logical observables, and original detectors intact. Stim validates the determinism of the augmented detectors. A control in the rates table (`hadamard_frame_only`) uses the emitted circuit with its native frame updates alone.

The sector probe in the paper's software finds two logical-bearing components on the native detectors. For each bit independently we keep its component as primary and place all remaining detectors, including every exposed flag, in its witness graph. We retain the full undecomposed fault mechanisms with the selected logical label. The BSD+MWPM constructor checks that no witness-only mechanism flips that label and that the projected matching graph is graphlike. Both passes receive the same sampled detector row. Every nonzero syndrome is decoded by both BSDMWPM instances. The all-zero syndrome uses the prediction verified from both instances during setup. Every sampled shot contributes to the outcome histogram. BSD uses ten iterations, damping 0.5, calibration 1, and dirty threshold 0.05. The published Python backend and patched matching implementation provide the per-shot predictions. [BSD software](https://github.com/inmzhang/bsd-paper/tree/59faa849b79e157d804cff6da9cfe4d6936e03da)

Ordinary MWPM uses PyMatching on the native Stim detector error model with strict graphlike decomposition. On Hadamard shots, the sampler records both native and flag detectors and only native detector columns enter ordinary matching. Both decoders retain circuit feedback. The two decoder series use independently seeded circuit samples.

## Equal-depth control

The native regular round uses four entangling slots and the native Hadamard round uses five. The five-slot regular control uses the same regular BLOG graph and moves the fourth-layer CNOTs on alternating ancilla rows into a fifth slot. Both cubes participate in both halves of the split. This keeps the four-slot circuit’s CNOT count, qubit footprint, per-qubit gate order, reset/readout errors, and two-qubit noise. Each qubit that idles in either of the two slots receives the same per-slot depolarizing channel as in the native circuit. Each of the d rounds gains exactly one tick. The script checks the noiseless Stim flow generators, reference measurements, detector determinism, and observable count. This is one concrete five-slot regular schedule. The added time represents a hardware cost when the regular connector would otherwise run in four slots.

## Hadamard schedule variants

At p=0.003 we also ran 4,194,304 shots per arm at d=5,7,9 for three versions of the flagged Hadamard circuit. We scheduled disjoint couplings as early or as late as their per-qubit dependencies allow within the original five slots. Preparation, readout, cat construction, flag handling, and every gate on each qubit retain their order. The experiment verifies identical noiseless stabilizer flows and identical sets of single-fault detector and logical signatures including flag bits. It recomputes the idle noise per slot. The rates table labels this independent test as original, early, and late. The retiming.csv file compares the variants to their original schedule. Word-error point estimates changed by −0.3% to +2.0% across the six comparisons, and every conservative 95% ratio interval included one. These changes did not establish an improvement.

## Data and figures

- [X-basis observable](../../docs/assets/experiments/ported-pipes/observable-x.png) shows the XX failure rate for both regular schedules and the XZ failure rate for the Hadamard schedule.
- [Z-basis observable](../../docs/assets/experiments/ported-pipes/observable-z.png) shows the ZZ failure rate for both regular schedules and the ZX failure rate for the Hadamard schedule. Both figures use the same probability axes and distance colors.
- Dashed lines with open squares show ordinary MWPM in every panel. Solid lines with filled circles show BSD+MWPM.
- `rates.csv` (BSD+MWPM) and `mwpm-rates.csv` (ordinary MWPM) contain the four mutually exclusive outcome counts, marginal and word failure rates, and pointwise two-sided 95% Clopper–Pearson intervals. Open triangles show the upper endpoint at zero observed failures, offset slightly in x by distance so overlapping bounds stay visible.
- `ratios.csv` and `mwpm-ratios.csv` give the numerator / denominator for the word and both parities. Bounds divide opposite endpoints of two 97.5% exact binomial intervals, giving conservative pointwise coverage of at least 95%. An empty estimate with infinite upper endpoint indicates zero denominator failures.
- `mwpm-shards.json` stores the four outcome counts for each ordinary-MWPM shard and the hashes of its matching and sampling circuits. The order is neither, X only, Z only, both.
- For BSD+MWPM, `shards*/` contains the source counts in 64 count partitions per cell. The refined d=11, p=0.001 cells and the five-slot regular d=9, p=0.001 cell use 1024 streams packed 16 per partition. Their original counts are in the eight .group files per arm. The run manifests record circuit hashes, budgets, and distances. The second run uses independent seeds and replaces the first for the prespecified refinement grid (all d ≥ 5 and p ≤ 0.002). Its fixed budgets were chosen after the initial sweep. All other cells use the initial sweep.

## Reproduction

The [published figures and tables](../../docs/assets/experiments/ported-pipes/) accompany a [sample archive](../../docs/assets/experiments/ported-pipes/samples.zip) with the native 3D meshes, Stim circuits, run manifests, and raw counts. Run the commands below from this directory. Sampling used Python 3.12.16, Stim 1.16.0, NumPy 2.5.5, PyMatching 2.4.0, and BSD 0.1.0 with the paper’s patched matching backend. Stim bitstreams can depend on the CPU architecture and version.

To verify the archived counts and regenerate the figures, install NumPy, SciPy and Matplotlib, then run the commands below.

```sh
unzip -q ../../docs/assets/experiments/ported-pipes/samples.zip
python pack_groups.py
python analyze.py
```

To repeat an ordinary-MWPM shard on Linux, run `python sample_mwpm.py LAYOUT DISTANCE PPM SHARD CELL_SHOTS`. Use the shot count from `mwpm-rates.csv`. Shard indices start at zero. For example, `python sample_mwpm.py regular 3 10000 0 65536` prints the four counts for the four-slot circuit at p = 0.01. With the experiment dependencies installed, `python feedback_distance.py` reproduces the feedback control table.

To regenerate the circuits, use the Bloq and BSD revisions listed above. The native-circuit generator checks both port Pauli products and verifies a noiseless batch. The circuit transformations check detector determinism. Use these commands.

```sh
python prepare.py
python refine.py
python flag_manifest.py
python five_slots.py
python retime.py
```

To repeat a sampling cell on Linux, run `python sample.py INDEX MANIFEST` for its zero-based row in `manifest.json`, `refinement.json`, `flags.json`, `flags2.json`, `five.json`, `five2.json`, or `retime.json`. For rows 0 and 1 of `refinement.json`, row 0 of `flags2.json`, and rows 0 and 5 of `five2.json`, run `python sample.py INDEX MANIFEST GROUP` once for each group from 0 through 7. Run `pack_groups.py` after all groups finish. Pin the BLAS and Rayon thread pools to one thread per worker. The worker count defaults to four and follows `SLURM_CPUS_PER_TASK` on Slurm.

To regenerate the paired figure, build the native editor with `cargo build --locked -p bloq_editor` at the repository root. From this directory, run `python render.py` with Pillow 10.1 or later. It captures each BLOG graph with the editor’s `--render-blog` command and places the two views side by side at the same scale.
