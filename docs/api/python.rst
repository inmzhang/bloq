Python API Reference
====================

The ``bloq`` module exposes the top-level compilation, verification, and
visualization pipeline—authoring or loading a ``BlockGraph``, compiling to a
``Bloq`` physical program, and lowering to ``stim.Circuit`` or ``VmProgram``.
The ``bloq.ir`` submodule exposes the concrete node, template, detector-bundle,
and recipe types backing ``Bloq`` inspection and editing. Both namespaces bind
directly to native Rust structures without intermediate Python wrappers.

Signatures are extracted automatically from ``pyo3-stub-gen`` type stubs; see
:doc:`Quick Start <../getting-started/quickstart>` for introductory examples.

.. currentmodule:: bloq

.. automodule:: bloq.ir

Compilation
-----------

``compile`` lowers a flat or hierarchical ``BlockGraph`` at an odd code distance
in ``3..=255`` into a ``Bloq`` program (pass ``validate=True`` to run the full
whole-program IR audit in addition to local stage checks).

One-shot ``compile`` calls share a process-wide template cache without automatic
eviction; call ``clear_compile_cache`` between large parameter sweeps, or
instantiate ``CompileContext`` for thread-safe isolated caching and fixed
configuration. Override ``ModuleCertificationLimits`` budgets via
``limits={"FIELD": count}`` (``None`` disables a specific field cap).

.. autofunction:: bloq.compile

.. autoclass:: bloq.CompileContext
   :members:
   :undoc-members:

.. autofunction:: bloq.clear_compile_cache

.. autofunction:: bloq.is_valid_distance

Clifford proxies
----------------

Clifford proxies certify the guarded correlation space, pin selective caps to a
jointly reachable measurement-arm vector (explicitly or via a reproducible PRNG
seed), and replace ``T`` blocks with ideal stabilizer input ports for static
circuit-distance analysis (see :doc:`Verification and Limitations <../backends/verification>`).
Structural ``branch`` regions must be projected prior to proxy compilation.

.. autofunction:: bloq.compile_clifford_proxy

.. autofunction:: bloq.compile_random_clifford_proxy

Source authoring
----------------

``BlockGraph`` represents spacetime blocks, pipes, actions, and hierarchical
module definitions, preserving module hierarchy across ``BLOG`` load/save and
compilation. Call ``flatten()`` only when an explicit flat projection is
required (such as automatic port filling). See :doc:`BLOG Format <../graphs/blog>`
for textual syntax.

.. autoclass:: bloq.BlockGraph
   :members:
   :undoc-members:

.. autoclass:: bloq.Block
   :members:
   :undoc-members:

.. autoclass:: bloq.BlockKind
   :members:
   :undoc-members:

.. autoclass:: bloq.Pipe
   :members:
   :undoc-members:

.. autoclass:: bloq.Action
   :members:
   :undoc-members:

.. autoclass:: bloq.ActionDag
   :members:
   :undoc-members:

.. autoclass:: bloq.Branch
   :members:
   :undoc-members:

.. autoclass:: bloq.BranchArm
   :members:
   :undoc-members:

.. autoclass:: bloq.MeasureTarget
   :members:
   :undoc-members:

.. autoclass:: bloq.FeedbackTarget
   :members:
   :undoc-members:

.. autoclass:: bloq.Expr
   :members:
   :undoc-members:

.. autoclass:: bloq.GalleryItem
   :members:
   :undoc-members:

IR programs and graph traversal
-------------------------------

``Bloq`` owns the compiled dependency DAG, shared pools, and nested
``RepeatUntilSuccess`` regions. Codec loaders validate syntactic structure
without running ``validate()``. ``BloqStats`` counts each stored region body
once regardless of runtime retry counts.

Node IDs are local to each ``SubGraph`` level; pair them with ``WalkNode.path``
when addressing nested region bodies. Read accessors return detached snapshots,
so program mutations must go through ``Bloq`` editing methods.

.. autoclass:: bloq.Bloq
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BloqStats
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.SubGraph
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BloqNode
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BloqNodeKind
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BloqEdge
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BloqEdgeRef
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.WalkNode
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.NodeKey
   :members:
   :undoc-members:

Quantum circuits and templates
------------------------------

A ``Template`` stores a reusable relative-coordinate physical circuit, internal
detectors, loop states, restarts, and open boundary flows; a
``TemplateInstance`` binds a ``Template`` to a concrete 2D lattice offset and
record namespace inside a ``QuantumNode``. ``QuantumGuard`` controls conditional
instance/detector/restart membership, and ``TemporalPipe`` / ``PipePadding``
describe inter-stage quantum seams and memory-round templates.

.. autoclass:: bloq.ir.Circuit
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.CircuitOp
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ConditionalCorrection
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ExpandedMeasurementColumns
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.Template
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.TemplateInstance
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.QuantumNode
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.QuantumGuard
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.TemporalPipe
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.PipeSeam
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.PipePadding
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.MemoryRoundTarget
   :members:
   :undoc-members:

Classical control and readouts
------------------------------

``Value`` edges bind producer outputs (``Corrected`` or ``Flip``) to numbered
consumer input slots referenced by ``ClassicalExpr``. ``RegionNode``
encapsulates ``RepeatUntilSuccess`` retry bodies (repeating while the restart
predicate evaluates to ``True``). Conditional ``activation`` gates evaluation
without XORing into readout parities.

.. autoclass:: bloq.ir.ClassicalNode
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ClassicalExpr
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ClassicalResolution
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ValueInput
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ObservableOutput
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ValueRef
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ValueRole
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.RegionNode
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.RegionKind
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.RegionRef
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.InstanceMeasurement
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.FramePair
   :members:
   :undoc-members:

Detectors and restart syndromes
-------------------------------

Detector and restart parities combine template-local or instance-qualified
measurements with constant reference signs and ``REPEAT`` loop-carried state
registers. ``QuantumNode`` instances carry both inline ``NodeDetector`` rows and
parameterized ``DetectorBundleUse`` references, while ``ReadoutRecipe`` entries
deduplicate shared observable measurement and boundary-operator lists.

.. autoclass:: bloq.ir.DetectorTerm
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.TemplateParity
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.TemplateDetector
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.TemplateRestart
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.TemplateRepeatState
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.NodeParity
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.NodeDetector
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.NodeRestart
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.ReadoutRecipe
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.DetectorBundle
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.DetectorBundleUse
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BundleDetector
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BundleDetectorTerm
   :members:
   :undoc-members:

Logical boundaries and provenance
---------------------------------

``LogicalOutput`` anchors logical X/Z Pauli operators to a specific owning
``TemplateInstance`` (physical coordinate equality across time does not identify
distinct logical cuts). ``NodeProvenance`` and ``InstanceProvenance`` trace
compiled IR back to authored ``BlockGraph`` elements or mark compiler-synthesized
constructs.

.. autoclass:: bloq.ir.LogicalOutput
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.InstanceBoundaryOperator
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BoundaryFace
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.BoundaryFlow
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.NodeProvenance
   :members:
   :undoc-members:

.. autoclass:: bloq.ir.InstanceProvenance
   :members:
   :undoc-members:

Stim backend
------------

``compile_to_stim`` and ``emit_stim`` return a ``stim.Circuit`` for static
Clifford programs. Per-node emission plans, segmented circuits, Stim/Clifft
dialect converters, pure-Rust ``remap_stim_circuit``, and single-attempt
``T`` cultivation exporters support custom lowering and calibration workflows
(see :doc:`Backend Emission <../backends/emission>`).

.. autofunction:: bloq.compile_to_stim

.. autofunction:: bloq.emit_stim

.. autoclass:: bloq.ir.EmissionPlan
   :members:
   :undoc-members:

.. autofunction:: bloq.emit_plan_stim

.. autoclass:: bloq.PlanStim
   :members:
   :undoc-members:

.. autofunction:: bloq.emit_stim_segments

.. autofunction:: bloq.emit_stim_segments_pair

.. autoclass:: bloq.StimSegment
   :members:
   :undoc-members:

.. autoclass:: bloq.StimSegments
   :members:
   :undoc-members:

.. autofunction:: bloq.remap_stim_circuit

.. autofunction:: bloq.stim_to_clifft_text

.. autofunction:: bloq.clifft_to_stim_text

.. autofunction:: bloq.emit_isolated_t_attempts

.. autoclass:: bloq.IsolatedTAttemptArtifacts
   :members:
   :undoc-members:

.. autoclass:: bloq.IsolatedTAttemptManifest
   :members:
   :undoc-members:

VM verification
---------------

``run_noiseless`` executes compiled physical circuits, adaptive choices, and
``RepeatUntilSuccess`` regions with ideal boundaries and zero decoder flips,
reporting corrected single-qubit marginals and optional :math:`4^k - 1`
nontrivial joint Pauli expectations (:math:`k \le 6`), including reused output
patches.

.. autofunction:: bloq.run_noiseless

``lower_vm`` lowers ``Bloq`` IR once into a reusable ``VmProgram`` for seeded
causal timing, QEC wait, and stochastic mock-decoder simulations; verify
``not result.discarded`` before reading ``logical_bloch()`` (see
:doc:`VM Verification <../backends/vm>`).

.. autofunction:: bloq.lower_vm

.. autoclass:: bloq.VmProgram
   :members:
   :undoc-members:

.. autoclass:: bloq.VmRunResult
   :members:
   :undoc-members:

ZX logical analysis
-------------------

Translate a ``BlockGraph`` into its extended ``ZXGraph`` and inspect source
correlation surfaces prior to physical compilation (see
:doc:`Correlation Surfaces <../theory/correlation-surfaces>`).

.. autofunction:: bloq.to_zx_graph

.. autoclass:: bloq.ZXGraph
   :members:
   :undoc-members:

.. autoclass:: bloq.ZXNode
   :members:
   :undoc-members:

.. autoclass:: bloq.ZXEdge
   :members:
   :undoc-members:

.. autoclass:: bloq.Stabilizer
   :members:
   :undoc-members:

.. autoclass:: bloq.StabilizerGenerator
   :members:
   :undoc-members:

Pauli operators and geometry
----------------------------

Foundational unsigned Pauli strings, single-qubit Pauli bases, and signed/unsigned
3D lattice directions.

.. autoclass:: bloq.Pauli
   :members:
   :undoc-members:

.. autoclass:: bloq.PauliBasis
   :members:
   :undoc-members:

.. autoclass:: bloq.PauliString
   :members:
   :undoc-members:

.. autoclass:: bloq.Basis
   :members:
   :undoc-members:

.. autoclass:: bloq.Direction
   :members:
   :undoc-members:

.. autoclass:: bloq.UDirection
   :members:
   :undoc-members:

Errors and warnings
-------------------

Domain failures raise ``BloqError`` subclasses scoped by compilation or
execution stage (note that a budget-exhausted ``CompileError`` indicates a
resource cap rather than source invalidity). Standard Python lookups and
coercions raise ``IndexError``, ``KeyError``, ``TypeError``, ``OverflowError``,
or ``OSError``; compiler advisories emit ``CompileWarning``.

.. autoclass:: bloq.BloqError
   :members:
   :undoc-members:

.. autoclass:: bloq.InvalidArgumentError
   :members:
   :undoc-members:

.. autoclass:: bloq.ParseError
   :members:
   :undoc-members:

.. autoclass:: bloq.BlockGraphError
   :members:
   :undoc-members:

.. autoclass:: bloq.CompileError
   :members:
   :undoc-members:

.. autoclass:: bloq.CompileWarning
   :members:
   :undoc-members:

.. autoclass:: bloq.BloqValidationError
   :members:
   :undoc-members:

.. autoclass:: bloq.TextParseError
   :members:
   :undoc-members:

.. autoclass:: bloq.BinaryDecodeError
   :members:
   :undoc-members:

.. autoclass:: bloq.StimEmissionError
   :members:
   :undoc-members:

.. autoclass:: bloq.LowerError
   :members:
   :undoc-members:

.. autoclass:: bloq.RuntimeError
   :members:
   :undoc-members:

Format and metadata constants
-----------------------------

Canonical file extensions, ``BLOQIR 2`` codec version numbers, compiler metadata
keys, and package version string.

.. autodata:: bloq.ir.BLOQ_TEXT_EXTENSION

.. autodata:: bloq.ir.BLOQ_TEXT_VERSION

.. autodata:: bloq.ir.BLOQ_BINARY_EXTENSION

.. autodata:: bloq.ir.BLOQ_BINARY_VERSION

.. autodata:: bloq.ir.CODE_DISTANCE_METADATA_KEY

.. autodata:: bloq.ir.CONVENTION_METADATA_KEY

.. autodata:: bloq.ir.CLIFFORD_PROXY_SEED_METADATA_KEY

.. autodata:: bloq.HONEST_T_TAG

.. autodata:: bloq.__version__
