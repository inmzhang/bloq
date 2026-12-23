//! Reusable module certificates, summaries, and composed correlation supports.

mod proxy;
pub(crate) mod relations;

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, OnceLock};

use glam::IVec3;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::program::{projection_limit, qualified_name, resource_limit};
use crate::zx::{FlowWitness, ProjectionLimits, ZXGraph};
use crate::{
    Basis, Block, BlockGraph, BlockKind, Direction, InstancePort, ModuleCertificationError,
    ModuleCertificationLimits, ModuleError, ModuleInstance, ModuleOrientation, Pauli, PauliString,
    PhasedPauliString, Pipe, QuantumConnection, QuantumPort, StabilizerGenerators, UDirection,
    checked_add_position,
};

/// Geometry and basis data recorded when a module Port is removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ModulePortSignature {
    /// Direction from the removed port toward its interior neighbor.
    pub direction: Direction,
    /// Whether the removed port seam carries a Hadamard basis change.
    pub hadamard: bool,
    /// Interior block's boundary basis on each lattice axis.
    pub interior_bases: [Option<Basis>; 3],
    /// Duration of an interior block that participates in spatial surgery.
    spatial_height: Option<crate::CubeHeight>,
}

impl ModulePortSignature {
    /// Returns this port geometry in `orientation`.
    pub(crate) fn with_orientation(self, orientation: ModuleOrientation) -> Self {
        Self {
            direction: orientation.rotate_direction(self.direction),
            hadamard: self.hadamard,
            interior_bases: orientation.rotate_axis_values(self.interior_bases),
            spatial_height: self.spatial_height,
        }
    }

    fn check_spatial_height(
        self,
        other: Option<crate::CubeHeight>,
        module: &str,
    ) -> Result<(), ModuleCertificationError> {
        if self.direction.is_spatial()
            && let Some((a, b)) = self.spatial_height.zip(other)
            && a != b
        {
            return Err(invalid(
                module,
                &format!("spatial seam has incompatible heights {a} and {b}"),
            ));
        }
        Ok(())
    }
}

/// Definition-owned factored correlation relations shared by production and public summaries.
#[doc(hidden)]
#[derive(Debug)]
pub struct PreparedModuleRelations {
    name: String,
    implementation_key: String,
    limits: ModuleCertificationLimits,
    relation: Arc<relations::ModuleRelations>,
    relations: OnceLock<HashMap<String, Arc<relations::ModuleRelations>>>,
    interface_certified: OnceLock<()>,
    dependencies: HashMap<String, Arc<PreparedModuleRelations>>,
    definition: BlockGraph,
    // An empty identity wrapper adds only a path component. Materialize
    // its qualified records only when an actual consumer asks for them.
    linked: OnceLock<crate::LinkedModuleDefinition>,
    namespace_only: bool,
    // Parent rotations must see authored bases before shadowed-face repair.
    unnormalized: Option<BlockGraph>,
}

impl PreparedModuleRelations {
    /// Compose a production correlation space from the same definition relations
    /// used to construct this summary's signed presentation.
    ///
    /// # Errors
    ///
    /// Returns an error if geometry, Boolean work, or configured limits fail.
    #[doc(hidden)]
    pub fn compose(
        &self,
        topology: crate::GuardedTopology,
        sites: &HashMap<IVec3, crate::MaterializedModuleSite>,
    ) -> Result<crate::GuardedSurfaceSpace, crate::BlockGraphError> {
        crate::GuardedSurfaceSpace::build::<true>(topology, sites, self.limits, self.relations())
    }

    /// Checks that `graph`, an orientation of this definition, closes its
    /// readouts before outputs (C0) using this definition's relations.
    ///
    /// # Errors
    ///
    /// Returns an error if composition, readout planning, or a limit fails.
    #[doc(hidden)]
    pub fn certify_interface(
        &self,
        graph: &BlockGraph,
        sites: &HashMap<IVec3, crate::MaterializedModuleSite>,
    ) -> Result<(), ModuleCertificationError> {
        crate::GuardedTopology::new(graph, self.limits)
            .and_then(|topology| self.compose(topology, sites))
            .and_then(crate::GuardedSurfaceSpace::plan_readouts)
            .map(drop)
            .map_err(|source| certification_error(&self.name, source))
    }

    fn relations(&self) -> &HashMap<String, Arc<relations::ModuleRelations>> {
        self.relations.get_or_init(|| self.collect_relations())
    }

    fn collect_relations(&self) -> HashMap<String, Arc<relations::ModuleRelations>> {
        let mut result = HashMap::new();
        let mut pending = vec![(String::new(), self)];
        while let Some((path, summary)) = pending.pop() {
            // The entry module is never instantiated; its seams belong to
            // global composition rather than the reusable definition inventory.
            let mut path = path;
            let mut summary = summary;
            while let Some(instance) = summary.definition.namespace_instance() {
                crate::program::append_name(&mut path, &instance.name);
                summary = &summary.dependencies[&instance.definition];
            }
            if summary.name != BlockGraph::ENTRY_MODULE {
                result.insert(path.clone(), Arc::clone(&summary.relation));
            }
            pending.extend(summary.definition.instances.iter().map(|instance| {
                (
                    qualified_name(&path, &instance.name),
                    summary.dependencies[&instance.definition].as_ref(),
                )
            }));
        }
        result
    }

    /// Counts seam equations eliminated and reused across the definition tree.
    #[doc(hidden)]
    pub fn relation_work(&self) -> (usize, usize) {
        let mut seen = FxHashSet::default();
        let mut pending = vec![self];
        let mut total = (0, 0);
        while let Some(summary) = pending.pop() {
            if seen.insert(Arc::as_ptr(&summary.relation)) {
                pending.extend(summary.dependencies.values().map(Arc::as_ref));
                if summary.name != BlockGraph::ENTRY_MODULE {
                    let work = summary.relation.work();
                    total.0 += work.0;
                    total.1 += work.1;
                }
            }
        }
        total
    }

    /// Linked geometry in this definition's authored coordinates, before a
    /// parent consumes its public ports. Shared by planning and physical preparation.
    #[doc(hidden)]
    pub fn linked(&self) -> &crate::LinkedModuleDefinition {
        self.linked.get_or_init(|| {
            let (source, prefix) = self.source_definition("");
            let linked = source
                .linked
                .get()
                .expect("a concrete definition is prepared");
            // Only wrappers around action-free, unbranched definitions defer
            // linking. There are no classical names to validate here.
            let mut result = linked.clone();
            result.bit_outputs.clear();
            for site in result.sites.values_mut() {
                site.instance_path = if site.instance_path.is_empty() {
                    prefix.clone()
                } else {
                    qualified_name(&prefix, &site.instance_path)
                };
            }
            result
        })
    }

    fn source_definition(&self, prefix: &str) -> (&Self, String) {
        let mut source = self;
        let mut scope = prefix.to_owned();
        while source.namespace_only {
            let instance = source
                .definition
                .namespace_instance()
                .expect("only identity wrappers defer linking");
            crate::program::append_name(&mut scope, &instance.name);
            source = &source.dependencies[&instance.definition];
        }
        (source, scope)
    }

    /// Returns the summarized module definition name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Lookup key for preparation. Child identities are checked separately.
    #[doc(hidden)]
    pub fn implementation_key(&self) -> &str {
        &self.implementation_key
    }

    /// Returns this summary and each reachable definition exactly once.
    #[doc(hidden)]
    pub fn definitions(self: &Arc<Self>) -> Vec<Arc<Self>> {
        let mut definitions = Vec::new();
        let mut seen = FxHashSet::default();
        let mut pending = vec![Arc::clone(self)];
        while let Some(summary) = pending.pop() {
            if seen.insert(summary.name.clone()) {
                pending.extend(summary.dependencies.values().cloned());
                definitions.push(summary);
            }
        }
        definitions
    }
}

/// Canonical signed Pauli relation over one module's declared Ports.
#[derive(Debug, Clone)]
pub struct ModuleSummary {
    name: String,
    limits: ModuleCertificationLimits,
    prepared: Arc<PreparedModuleRelations>,
    dependencies: HashMap<String, Arc<ModuleSummary>>,
    ports: Vec<QuantumPort>,
    /// Public boundary rows precede the closed rows in the complete certificate.
    boundary_len: usize,
    /// Complete signed rows retain boundary-zero support and exact local witnesses.
    certificate_rows: Vec<SupportedRow>,
}

impl ModuleSummary {
    /// Compose a production correlation space from the same definition relations
    /// used to construct this summary's signed presentation.
    ///
    /// # Errors
    ///
    /// Returns an error if geometry, Boolean work, or configured limits fail.
    #[doc(hidden)]
    pub fn compose(
        &self,
        topology: crate::GuardedTopology,
        sites: &HashMap<IVec3, crate::MaterializedModuleSite>,
    ) -> Result<crate::GuardedSurfaceSpace, crate::BlockGraphError> {
        self.prepared.compose(topology, sites)
    }

    /// Counts seam equations eliminated and reused across the shared definition tree.
    #[doc(hidden)]
    pub fn relation_work(&self) -> (usize, usize) {
        self.prepared.relation_work()
    }

    /// Returns the summarized module definition name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Finds a definition summary already built as part of this root summary.
    #[doc(hidden)]
    pub fn definition(&self, name: &str) -> Option<&ModuleSummary> {
        let mut pending = vec![self];
        let mut seen = FxHashSet::default();
        while let Some(summary) = pending.pop() {
            if summary.name == name {
                return Some(summary);
            }
            if seen.insert(summary.name.as_str()) {
                pending.extend(summary.dependencies.values().map(Arc::as_ref));
            }
        }
        None
    }

    /// Returns public quantum ports in interface declaration order.
    pub fn quantum_ports(&self) -> &[QuantumPort] {
        &self.ports
    }

    /// Iterates over signed public boundary relations.
    pub fn boundary_rows(&self) -> impl ExactSizeIterator<Item = &PhasedPauliString> {
        self.certificate_rows[..self.boundary_len]
            .iter()
            .map(|row| &row.signed)
    }

    fn materialize_certificate_rows(
        &self,
        zx: &ZXGraph,
        transform: impl Fn(IVec3) -> Result<IVec3, crate::BlockGraphError>,
    ) -> Result<Vec<PhasedPauliString>, ModuleCertificationError> {
        // PauliString holds two BitVecs, each rounded to a 512-bit block.
        let words = self
            .certificate_rows
            .len()
            .checked_mul(zx.total_ids().div_ceil(512))
            .and_then(|blocks| blocks.checked_mul(16));
        if words.is_none_or(|words| words > self.limits.max_matrix_words) {
            return Err(resource_limit(
                &self.name,
                "dense matrix words",
                words.unwrap_or(usize::MAX),
                self.limits.max_matrix_words,
            ));
        }
        let mut replay = zx.flow_witness_replayer();
        self.certificate_rows
            .iter()
            .map(|row| {
                let paulis = materialize_summary_row(
                    &row.signed.paulis,
                    &row.support,
                    &self.ports,
                    zx,
                    &transform,
                    &self.name,
                )?;
                let witness = row
                    .witness
                    .transformed(ModuleOrientation::IDENTITY, &transform)
                    .map_err(|source| ModuleCertificationError::Graph {
                        module: self.name.clone(),
                        source,
                    })?;
                let witnessed = replay(&witness, &paulis).ok_or_else(|| {
                    invalid(
                        &self.name,
                        "composed certificate witness does not fit the linked graph",
                    )
                })?;
                if witnessed.paulis != paulis {
                    return Err(invalid(
                        &self.name,
                        "composed certificate witness does not reproduce its positioned support",
                    ));
                }
                Ok(witnessed)
            })
            .collect()
    }

    fn runtime_error(&self, source: crate::RuntimeBasisError) -> ModuleCertificationError {
        match source {
            crate::RuntimeBasisError::Stabilizer(crate::StabilizerError::ResourceLimited {
                phase,
                observed,
                limit,
            }) => resource_limit(&self.name, phase, observed, limit),
            source => ModuleCertificationError::Runtime {
                module: self.name.clone(),
                source,
            },
        }
    }
}

fn materialize_summary_row(
    boundary: &PauliString,
    support: &PositionedSupport,
    ports: &[QuantumPort],
    zx: &ZXGraph,
    transform: impl Fn(IVec3) -> Result<IVec3, crate::BlockGraphError>,
    module: &str,
) -> Result<PauliString, ModuleCertificationError> {
    let mut support =
        support
            .transformed(&transform)
            .map_err(|source| ModuleCertificationError::Graph {
                module: module.to_string(),
                source,
            })?;
    for (column, port) in ports.iter().enumerate() {
        let pauli = boundary.get(column);
        if pauli == Pauli::I {
            continue;
        }
        let position =
            transform(port.position).map_err(|source| ModuleCertificationError::Graph {
                module: module.to_string(),
                source,
            })?;
        if let Some(existing) = support.nodes.insert(position, pauli)
            && existing != pauli
        {
            return Err(invalid(
                module,
                &format!(
                    "certificate support repeats public Port {position}: interior {existing}, boundary {pauli}"
                ),
            ));
        }
    }
    support.materialize(zx).ok_or_else(|| {
        invalid(
            module,
            "composed certificate support does not fit the linked graph",
        )
    })
}

#[derive(Clone)]
struct BindSeam {
    block: IVec3,
    endpoint: IVec3,
    signature: ModulePortSignature,
}

#[derive(Debug, Clone)]
struct SupportedRow {
    signed: PhasedPauliString,
    support: PositionedSupport,
    witness: FlowWitness,
}

/// Sparse full-surface support. Keeping positions rather than a hierarchy-wide
/// dense row makes instance transforms O(surface weight), and connected Port
/// support can be removed before same-position parent blocks are merged.
#[derive(Debug, Clone, Default)]
struct PositionedSupport {
    nodes: FxHashMap<IVec3, Pauli>,
    /// Directed edge support in the first endpoint's Pauli frame.
    edges: FxHashMap<(IVec3, IVec3), Pauli>,
}

impl PositionedSupport {
    fn from_paulis(mut paulis: PauliString, zx: &ZXGraph) -> Self {
        // Cross centers are ORs of incident support, not independent GF(2) bits.
        zx.clear_cross_centers(std::slice::from_mut(&mut paulis));
        let mut support = Self::default();
        for (column, pauli) in paulis.iter_support() {
            if column < zx.nodes().len() {
                let node = zx.nodes()[column];
                if !node.kind.is_port() {
                    support.nodes.insert(node.pos, pauli);
                }
            } else {
                let edge = zx.edges()[column - zx.nodes().len()];
                if edge.n1 <= edge.n2 {
                    debug_assert_eq!(
                        pauli,
                        paulis.get(zx.edge_id(edge.n2, edge.n1).expect("paired edge"))
                    );
                    support
                        .edges
                        .insert((zx.nodes()[edge.n1].pos, zx.nodes()[edge.n2].pos), pauli);
                }
            }
        }
        support
    }

    fn transformed(
        &self,
        transform: impl Fn(IVec3) -> Result<IVec3, crate::BlockGraphError>,
    ) -> Result<Self, crate::BlockGraphError> {
        Ok(Self {
            nodes: self
                .nodes
                .iter()
                .map(|(&position, &pauli)| Ok((transform(position)?, pauli)))
                .collect::<Result<_, crate::BlockGraphError>>()?,
            edges: self
                .edges
                .iter()
                .map(|(&(left, right), &pauli)| Ok(((transform(left)?, transform(right)?), pauli)))
                .collect::<Result<_, crate::BlockGraphError>>()?,
        })
    }

    fn materialize(&self, zx: &ZXGraph) -> Option<PauliString> {
        let mut row = PauliString::new(zx.total_ids());
        for (&position, &pauli) in &self.nodes {
            row.set(zx.node_at(position)?.id, pauli);
        }
        for (&(source, target), &pauli_at_source) in &self.edges {
            let source_id = zx.node_at(source)?.id;
            let target_id = zx.node_at(target)?.id;
            let forward = zx.edge_id(source_id, target_id)?;
            let reverse = zx.edge_id(target_id, source_id)?;
            let edge = &zx.edges()[forward - zx.nodes().len()];
            let mut stored = pauli_at_source;
            if source_id > target_id && edge.hadamard {
                stored = stored.flip();
            }
            row.set(forward, stored);
            row.set(reverse, stored);
        }
        // A spatial rotation can recolor a degree-two identity spider, changing
        // which component was stored as raw node support. Recover its native
        // component from the broadcast on all incident arms. Isolated nodes
        // retain their explicit raw support.
        for node in zx
            .nodes()
            .iter()
            .filter(|node| matches!(node.kind, crate::NodeKind::X | crate::NodeKind::Z))
        {
            let Some(neighbors) = zx
                .neighbors(node.id)
                .filter(|neighbors| !neighbors.is_empty())
            else {
                continue;
            };
            let native = node.kind.cross_pauli().flip();
            let broadcast = neighbors.iter().all(|&neighbor| {
                let edge = zx.edge_between(node.id, neighbor).expect("incident edge");
                let axis = if edge.hadamard && node.id > neighbor {
                    native.flip()
                } else {
                    native
                };
                row.get(edge.id) & axis
            });
            let current = row.get(node.id);
            if (current & native) != broadcast {
                row.set(node.id, current ^ native);
            }
        }
        // Witness replay owns the phase, including changes of endpoint frame.
        zx.clear_cross_centers(std::slice::from_mut(&mut row));
        Some(row)
    }
}

struct ModuleGeometry<'a> {
    ports: &'a [QuantumPort],
    signatures: Vec<ModulePortSignature>,
}

#[derive(Clone, Copy)]
struct PortGeometry<'a> {
    instance: &'a ModuleInstance,
    port: &'a QuantumPort,
    signature: ModulePortSignature,
}

impl BlockGraph {
    /// Builds the root's signed presentation from reusable definition relations.
    /// Native concurrency defaults to the available cores capped at four.
    ///
    /// # Errors
    ///
    /// Returns an error if validation, certification, or a resource limit fails.
    pub fn summarize_root(
        &self,
        limits: ModuleCertificationLimits,
    ) -> Result<Arc<ModuleSummary>, ModuleCertificationError> {
        self.summarize_root_with_jobs(limits, default_module_jobs())
    }

    /// Builds the root summary using at most `jobs` concurrent module workers.
    ///
    /// Definitions at the same dependency depth run in parallel on native
    /// targets. WebAssembly remains serial.
    ///
    /// # Errors
    ///
    /// Returns an error if validation, certification, or a resource limit fails.
    pub fn summarize_root_with_jobs(
        &self,
        limits: ModuleCertificationLimits,
        jobs: NonZeroUsize,
    ) -> Result<Arc<ModuleSummary>, ModuleCertificationError> {
        self.validate_for_preparation(limits)?;
        self.prepare_module_summary_with_cache(limits, jobs, |_| None)
            .map(|(_, summary)| summary)
    }

    /// Prepare reusable factored relations without constructing dense signed presentations.
    /// Source is validated before `cached` is consulted by structural key,
    /// and reuse requires matching child objects and limits. Lookups may run concurrently.
    ///
    /// # Errors
    ///
    /// Returns an error if validation, child certification, or a resource limit fails.
    #[doc(hidden)]
    pub fn prepare_module_relations_with_cache(
        &self,
        limits: ModuleCertificationLimits,
        jobs: NonZeroUsize,
        cached: impl Fn(&str) -> Option<Arc<PreparedModuleRelations>> + Sync,
    ) -> Result<Arc<PreparedModuleRelations>, ModuleCertificationError> {
        self.validate_for_preparation(limits)?;
        self.prepare_validated_module_relations(limits, jobs, cached)
    }

    /// [`Self::prepare_module_relations_with_cache`] for source that already passed
    /// [`Self::validate_with_limits`] under the same limits.
    ///
    /// # Errors
    ///
    /// Returns an error if child certification or a resource limit fails.
    #[doc(hidden)]
    pub fn prepare_validated_module_relations(
        &self,
        limits: ModuleCertificationLimits,
        jobs: NonZeroUsize,
        cached: impl Fn(&str) -> Option<Arc<PreparedModuleRelations>> + Sync,
    ) -> Result<Arc<PreparedModuleRelations>, ModuleCertificationError> {
        self.prepare_relations(limits, jobs, &cached, true)
    }

    /// Prepare relations and their signed presentation, reusing each composed
    /// space for child-interface certification. Source must already have
    /// passed [`Self::validate_for_preparation`] under the same limits.
    ///
    /// # Errors
    ///
    /// Returns an error if certification or presentation fails.
    #[doc(hidden)]
    pub fn prepare_module_summary_with_cache(
        &self,
        limits: ModuleCertificationLimits,
        jobs: NonZeroUsize,
        cached: impl Fn(&str) -> Option<Arc<PreparedModuleRelations>> + Sync,
    ) -> Result<(Arc<PreparedModuleRelations>, Arc<ModuleSummary>), ModuleCertificationError> {
        let prepared = self.prepare_relations(limits, jobs, &cached, false)?;
        let summary = summarize_prepared(&prepared, jobs, false)?;
        Ok((prepared, summary))
    }

    /// A signed presentation remains inspectable without causal readouts.
    /// Full validation also checks the root on the same composed space.
    pub(crate) fn validate_root_summary(&self) -> Result<(), ModuleCertificationError> {
        let jobs = default_module_jobs();
        let prepared =
            self.prepare_relations(ModuleCertificationLimits::DEFAULT, jobs, &|_| None, false)?;
        summarize_prepared(&prepared, jobs, true).map(drop)
    }

    /// Validates source, or a plain graph's local body, before preparation.
    /// Malformed source must not reach cache keys or preparation.
    ///
    /// # Errors
    ///
    /// Returns an error if validation or a resource limit fails.
    #[doc(hidden)]
    pub fn validate_for_preparation(
        &self,
        limits: ModuleCertificationLimits,
    ) -> Result<(), ModuleCertificationError> {
        if self.has_module_structure() {
            self.validate_with_limits(limits)
                .map_err(|error| self.module_source_error(error))
        } else {
            self.validate_resource_limits(limits)
                .and_then(|()| self.validate_source())
                .map_err(|source| ModuleCertificationError::Graph {
                    module: self.name.clone(),
                    source,
                })
        }
    }

    fn module_source_error(&self, error: ModuleError) -> ModuleCertificationError {
        ModuleCertificationError::Graph {
            module: self.name.clone(),
            source: crate::BlockGraphError::ModuleSource(Arc::new(error)),
        }
    }

    fn prepare_relations(
        &self,
        limits: ModuleCertificationLimits,
        jobs: NonZeroUsize,
        cached: &(impl Fn(&str) -> Option<Arc<PreparedModuleRelations>> + Sync),
        certify: bool,
    ) -> Result<Arc<PreparedModuleRelations>, ModuleCertificationError> {
        let inferred;
        let program = if self.has_module_structure() {
            self
        } else {
            inferred = self
                .clone_local_definition()
                .with_inferred_interface()
                .map_err(|error| self.module_source_error(error))?;
            inferred
                .validate_with_limits(limits)
                .map_err(|error| self.module_source_error(error))?;
            &inferred
        };
        prepare_validated_program(program, limits, jobs, cached, certify)
    }

    /// Physical endpoints of direct child-to-child pipes in declaration order.
    ///
    /// # Panics
    ///
    /// Panics if validated module geometry is internally inconsistent.
    pub fn direct_pipe_endpoints(&self, module: &str) -> Option<Vec<(IVec3, IVec3)>> {
        let definition = self.module(module)?;
        let geometry = module_geometries(module_postorder_from(self, [module]))
            .expect("validated module geometry remains valid");
        Some(direct_pipe_endpoints(definition, &geometry))
    }

    /// Physical direct-pipe endpoints for every module, sharing geometry work.
    ///
    /// # Panics
    ///
    /// Panics if validated module geometry is internally inconsistent.
    pub fn direct_pipe_endpoints_by_module(&self) -> HashMap<String, Vec<(IVec3, IVec3)>> {
        let roots = self.modules().map(|module| module.name.as_str());
        let geometry = module_geometries(module_postorder_from(self, roots))
            .expect("validated module geometry remains valid");
        self.modules()
            .map(|module| {
                (
                    module.name.clone(),
                    direct_pipe_endpoints(module, &geometry),
                )
            })
            .collect()
    }
}

fn direct_pipe_endpoints(
    definition: &BlockGraph,
    geometry: &HashMap<&str, ModuleGeometry<'_>>,
) -> Vec<(IVec3, IVec3)> {
    let children = definition
        .instances
        .iter()
        .map(|instance| {
            (
                instance.name.as_str(),
                (instance, &geometry[instance.definition.as_str()]),
            )
        })
        .collect::<HashMap<_, _>>();
    let position = |endpoint| {
        let port = validated_port(&children, endpoint);
        exposed_position(port.instance, port.port, port.signature)
            .expect("validated direct endpoint position fits")
    };
    definition
        .quantum_connections
        .iter()
        .filter_map(|connection| match connection {
            QuantumConnection::Pipe { output, input, .. } => {
                Some((position(output), position(input)))
            }
            _ => None,
        })
        .collect()
}

impl BlockGraph {
    /// Checks the whole source hierarchy's conservative expansion budgets.
    ///
    /// # Errors
    ///
    /// Returns typed declaration, cycle, graph, or resource-limit errors.
    pub fn validate_resource_limits(
        &self,
        limits: ModuleCertificationLimits,
    ) -> Result<(), crate::BlockGraphError> {
        if self.has_module_structure() {
            return self
                .validate_hierarchy_resource_limits(limits)
                .map_err(|error| crate::BlockGraphError::ModuleSource(Arc::new(error)));
        }
        self.validate_local_resource_limits(limits)
    }

    /// Checks authored geometry size before cloning or enumerating occupied cells.
    /// Both branch arms count; cube footprints use their cached height in cells.
    /// This checks `max_expanded_blocks` and `max_occupied_cells` only.
    ///
    /// # Errors
    ///
    /// Returns a [`crate::StabilizerError::ResourceLimited`] wrapped in
    /// [`crate::BlockGraphError::Stabilizer`] when a count exceeds its limit or
    /// cannot fit in `usize`.
    pub fn validate_local_resource_limits(
        &self,
        limits: ModuleCertificationLimits,
    ) -> Result<(), crate::BlockGraphError> {
        source_expansion_size(self, limits)
            .map(|_| ())
            .map_err(Into::into)
    }
}

fn add_expansion_size(
    size: &mut [usize; 3],
    amount: [usize; 3],
    limits: ModuleCertificationLimits,
) -> Result<(), crate::StabilizerError> {
    for ((current, amount), (phase, limit)) in size.iter_mut().zip(amount).zip([
        ("expanded blocks", limits.max_expanded_blocks),
        ("occupied footprint cells", limits.max_occupied_cells),
        ("expanded module instances", limits.max_expanded_instances),
    ]) {
        let next = current.checked_add(amount);
        if next.is_none_or(|next| next > limit) {
            return Err(crate::StabilizerError::ResourceLimited {
                phase,
                observed: next.unwrap_or(usize::MAX),
                limit,
            });
        }
        *current = next.expect("checked size fits");
    }
    Ok(())
}

fn source_expansion_size(
    source: &BlockGraph,
    limits: ModuleCertificationLimits,
) -> Result<[usize; 3], crate::StabilizerError> {
    let mut size = [0usize; 3];
    // The shown arm already lives in the body. Count its authored blocks only
    // when they differ from that body, so even an unvalidated source is bounded.
    let authored = source.branch_definitions().iter().flat_map(|region| {
        region.arm(!region.shown_true()).blocks().chain(
            region
                .shown_arm()
                .blocks()
                .filter(|block| source.get_block(block.pos()) != Some(*block)),
        )
    });
    for block in source.blocks().chain(authored) {
        let cells = match block.kind() {
            BlockKind::Walking(kind) => Some(kind.movement_3d()),
            BlockKind::PatchRotation(kind) => Some(kind.movement_3d()),
            _ => None,
        }
        .map_or_else(
            || block.height_cells() as usize,
            |movement| {
                // Moving blocks reserve their axis-aligned start/end bounding box.
                movement
                    .to_array()
                    .into_iter()
                    .map(|delta| delta.unsigned_abs() as usize + 1)
                    .product()
            },
        );
        add_expansion_size(&mut size, [1, cells, 0], limits)?;
    }
    Ok(size)
}

/// Count each definition once, then add its cached size for each instance edge.
/// Both branch arms and Ports consumed by seams count toward the allocation bound.
pub(crate) fn preflight_program_expansion(
    ordered: &[&BlockGraph],
    limits: ModuleCertificationLimits,
) -> Result<(), ModuleError> {
    let mut sizes = HashMap::<&str, [usize; 3]>::new();
    for module in ordered {
        let error = |source| {
            let crate::StabilizerError::ResourceLimited {
                phase,
                observed,
                limit,
            } = source
            else {
                unreachable!("size counting only reports resource limits")
            };
            program_geometry_error(
                &module.name,
                resource_limit(&module.name, phase, observed, limit),
            )
        };
        let mut size = source_expansion_size(module.local_body(), limits).map_err(error)?;
        add_expansion_size(&mut size, [0, 0, 1], limits).map_err(error)?;
        for instance in &module.instances {
            add_expansion_size(&mut size, sizes[instance.definition.as_str()], limits)
                .map_err(error)?;
        }
        sizes.insert(&module.name, size);
    }
    Ok(())
}

pub(crate) fn validate_program_geometry(
    program: &BlockGraph,
    ordered: &[&BlockGraph],
) -> Result<(), ModuleError> {
    for module in ordered
        .iter()
        .filter(|module| !module.instances.is_empty() && module.namespace_instance().is_none())
    {
        validate_composite_geometry(program, module)
            .map_err(|error| program_geometry_error(&module.name, error))?;
    }
    module_geometries(ordered.iter().copied()).map(drop)
}

fn module_postorder_from<'a>(
    program: &'a BlockGraph,
    roots: impl IntoIterator<Item = &'a str>,
) -> Vec<&'a BlockGraph> {
    let definitions = program
        .modules()
        .map(|module| (module.name.as_str(), module))
        .collect::<HashMap<_, _>>();
    crate::program::module_postorder(
        roots.into_iter().map(|name| definitions[name]),
        &definitions,
    )
    .expect("validated hierarchy is acyclic")
}

fn module_geometries<'a>(
    ordered: impl IntoIterator<Item = &'a BlockGraph>,
) -> Result<HashMap<&'a str, ModuleGeometry<'a>>, ModuleError> {
    let mut geometries = HashMap::new();
    for module in ordered {
        let name = module.name.as_str();
        let geometry = if module.instances.is_empty() {
            let body = module.copy_local_geometry().fix_shadowed_faces();
            let signatures = module
                .interface
                .quantum_ports
                .iter()
                .map(|port| port_signature(name, &body, port.position))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|error| program_geometry_error(name, error))?;
            ModuleGeometry {
                ports: &module.interface.quantum_ports,
                signatures,
            }
        } else {
            let mut children = HashMap::new();
            for instance in &module.instances {
                let geometry = &geometries[instance.definition.as_str()];
                children.insert(instance.name.as_str(), (instance, geometry));
            }

            let mut binds = Vec::new();
            for connection in &module.quantum_connections {
                match connection {
                    QuantumConnection::Input {
                        block,
                        input,
                        hadamard,
                    } => {
                        binds.push(geometry_bind_seam(input, *block, *hadamard, &children)?);
                    }
                    QuantumConnection::Output {
                        output,
                        block,
                        hadamard,
                    } => {
                        binds.push(geometry_bind_seam(output, *block, *hadamard, &children)?);
                    }
                    QuantumConnection::Pipe {
                        output,
                        input,
                        hadamard,
                    } => {
                        geometry_direct_seam(output, input, *hadamard, &children, name)
                            .map_err(|error| program_geometry_error(name, error))?;
                    }
                }
            }
            validate_bind_faces(module, &binds)
                .map_err(|error| program_geometry_error(name, error))?;
            let extra_pipes = binds
                .iter()
                .map(|bind| (bind.block, bind.signature.direction.as_udirection()))
                .collect::<Vec<_>>();
            let body = module
                .copy_local_geometry()
                .fix_shadowed_faces_with(&extra_pipes);
            validate_bind_bases(module, &body, &binds)
                .map_err(|error| program_geometry_error(name, error))?;
            ModuleGeometry {
                ports: &module.interface.quantum_ports,
                signatures: parent_signatures(module, &body, &binds)
                    .map_err(|error| program_geometry_error(name, error))?,
            }
        };
        geometries.insert(name, geometry);
    }
    Ok(geometries)
}

fn program_geometry_error(module: &str, error: ModuleCertificationError) -> ModuleError {
    ModuleError::InvalidGeometry {
        module: module.to_string(),
        source: error,
        span: None,
    }
}

/// Default worker count for summarizing or compiling a module hierarchy:
/// the machine's parallelism capped at 4, and always 1 on wasm.
pub fn default_module_jobs() -> NonZeroUsize {
    #[cfg(not(target_arch = "wasm32"))]
    {
        const MAX_JOBS: NonZeroUsize = NonZeroUsize::new(4).expect("4 is nonzero");
        std::thread::available_parallelism().map_or(NonZeroUsize::MIN, |jobs| jobs.min(MAX_JOBS))
    }
    #[cfg(target_arch = "wasm32")]
    {
        NonZeroUsize::MIN
    }
}

/// Maps `f` over `items` across at most `jobs` scoped worker threads, keeping
/// the results in input order.
///
/// Chunked rather than work-stealing: the callers
/// map over module definitions, whose per-item cost is uneven but whose counts
/// are small.
///
/// wasm has no threads, so it always runs serially.
///
/// # Panics
///
/// Panics if `f` panics in a worker thread.
///
// ponytail: scoped workers are enough; add a pool only if spawn profiles hot.
pub fn map_jobs<T: Sync, R: Send>(
    items: &[T],
    jobs: NonZeroUsize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    #[cfg(target_arch = "wasm32")]
    let _ = jobs;
    #[cfg(not(target_arch = "wasm32"))]
    if items.len() > 1 && jobs.get() > 1 {
        let worker_count = jobs.get().min(items.len());
        let f = &f;
        let cancellation = crate::CancellationToken::current();
        return std::thread::scope(|scope| {
            let workers = (0..worker_count)
                .map(|worker| {
                    let start = items.len() * worker / worker_count;
                    let end = items.len() * (worker + 1) / worker_count;
                    let chunk = &items[start..end];
                    let cancellation = cancellation.clone();
                    scope.spawn(move || {
                        let run = || chunk.iter().map(f).collect::<Vec<_>>();
                        match cancellation {
                            Some(token) => token.scope(run),
                            None => run(),
                        }
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .flat_map(|worker| worker.join().expect("map_jobs worker does not panic"))
                .collect()
        });
    }
    items.iter().map(f).collect()
}

fn certification_error(module: &str, source: crate::BlockGraphError) -> ModuleCertificationError {
    match source {
        crate::BlockGraphError::Stabilizer(crate::StabilizerError::ResourceLimited {
            phase,
            observed,
            limit,
        }) => resource_limit(module, phase, observed, limit),
        source => ModuleCertificationError::Graph {
            module: module.to_owned(),
            source,
        },
    }
}

fn prepare_validated_program(
    program: &BlockGraph,
    limits: ModuleCertificationLimits,
    jobs: NonZeroUsize,
    cached: &(impl Fn(&str) -> Option<Arc<PreparedModuleRelations>> + Sync),
    certify: bool,
) -> Result<Arc<PreparedModuleRelations>, ModuleCertificationError> {
    let mut depths = HashMap::new();
    let mut levels: Vec<Vec<&BlockGraph>> = Vec::new();
    let ordered = module_postorder_from(program, [program.root().name.as_str()]);
    let keys = crate::program::definition_keys(&ordered);
    for module in ordered {
        let depth = module
            .instances
            .iter()
            .map(|instance| depths[instance.definition.as_str()] + 1)
            .max()
            .unwrap_or(0);
        levels.resize_with(levels.len().max(depth + 1), Vec::new);
        levels[depth].push(module);
        depths.insert(module.name.as_str(), depth);
    }
    let mut prepared = HashMap::<String, Arc<PreparedModuleRelations>>::new();
    for level in levels {
        let results = map_jobs(&level, jobs, |&module| {
            if let Some(summary) = cached(&keys[&module.name]).filter(|summary| {
                // Fingerprints only locate candidates. Local source is exact
                // and every child must match the already checked object, so
                // even a transitive fingerprint collision is a cache miss.
                summary.limits == limits
                    && summary.implementation_key == keys[&module.name]
                    && (!certify || summary.interface_certified.get().is_some())
                    && module.instances.iter().all(|instance| {
                        summary
                            .dependencies
                            .get(&instance.definition)
                            .is_some_and(|cached| {
                                Arc::ptr_eq(cached, &prepared[&instance.definition])
                            })
                    })
            }) {
                return Ok(summary);
            }
            let graph_error = |source| certification_error(&module.name, source);
            let linked = OnceLock::new();
            let mut unnormalized = None;
            let defer = module.namespace_instance().is_some_and(|instance| {
                let child = &prepared[&instance.definition];
                child.linked.get().is_none_or(|linked| {
                    !linked.graph.has_actions() && linked.graph.branch_definitions().is_empty()
                })
            });
            if !defer {
                let mut record =
                    crate::program::link_module_definition_with(module, "", |instance, prefix| {
                        let child = &prepared[&instance.definition];
                        let (source, prefix) = child.source_definition(prefix);
                        let linked = source.linked.get().expect("child has been prepared");
                        let mut record = linked.in_scope(
                            &prefix,
                            source.unnormalized.as_ref().unwrap_or(&linked.graph),
                            &source.definition.interface,
                        )?;
                        if child.namespace_only {
                            record.bit_outputs.clear();
                        }
                        Ok(record)
                    })
                    .map_err(graph_error)?;
                let fixed = record.graph.fix_shadowed_faces();
                if record
                    .graph
                    .blocks()
                    .zip(fixed.blocks())
                    .any(|(lhs, rhs)| lhs.kind() != rhs.kind())
                {
                    unnormalized = Some(std::mem::replace(&mut record.graph, fixed));
                }
                linked.set(record).expect("newly linked definition");
            }
            let summary = Arc::new(PreparedModuleRelations {
                name: module.name.clone(),
                implementation_key: keys[&module.name].clone(),
                limits,
                relation: Arc::default(),
                relations: OnceLock::new(),
                interface_certified: OnceLock::new(),
                dependencies: module
                    .instances
                    .iter()
                    .map(|instance| {
                        (
                            instance.definition.clone(),
                            Arc::clone(&prepared[&instance.definition]),
                        )
                    })
                    .collect(),
                definition: module.clone_local_definition(),
                linked,
                namespace_only: defer,
                unnormalized,
            });
            // A parent consuming outputs must not conceal an invalid child interface.
            if certify && module.name != program.root().name {
                if !defer {
                    let linked = summary.linked();
                    summary.certify_interface(&linked.graph, &linked.sites)?;
                }
                summary.interface_certified.get_or_init(|| ());
            }
            Ok(summary)
        });
        for (module, summary) in level.iter().zip(results) {
            prepared.insert(module.name.clone(), summary?);
        }
    }
    Ok(Arc::clone(&prepared[&program.root().name]))
}

fn summarize_prepared(
    prepared: &Arc<PreparedModuleRelations>,
    jobs: NonZeroUsize,
    audit_root: bool,
) -> Result<Arc<ModuleSummary>, ModuleCertificationError> {
    let mut pending = vec![(Arc::clone(prepared), false)];
    let mut seen = FxHashSet::default();
    let mut depths = HashMap::new();
    let mut levels: Vec<Vec<Arc<PreparedModuleRelations>>> = Vec::new();
    while let Some((definition, exiting)) = pending.pop() {
        if exiting {
            let depth = definition
                .dependencies
                .keys()
                .map(|name| depths[name] + 1)
                .max()
                .unwrap_or(0);
            levels.resize_with(levels.len().max(depth + 1), Vec::new);
            depths.insert(definition.name.clone(), depth);
            levels[depth].push(definition);
        } else if seen.insert(definition.name.clone()) {
            pending.push((Arc::clone(&definition), true));
            pending.extend(
                definition
                    .dependencies
                    .values()
                    .cloned()
                    .map(|child| (child, false)),
            );
        }
    }
    let mut summaries = HashMap::new();
    for level in levels {
        let results = map_jobs(&level, jobs, |definition| {
            // A parent consuming outputs must not conceal an invalid child interface.
            let root = definition.name == prepared.name;
            let certify = if root {
                audit_root
            } else {
                definition.interface_certified.get().is_none()
            };
            summarize_definition(definition, &summaries, certify, root)
        });
        for (definition, summary) in level.iter().zip(results) {
            summaries.insert(definition.name.clone(), Arc::new(summary?));
        }
    }
    Ok(Arc::clone(&summaries[&prepared.name]))
}

fn summarize_definition(
    prepared: &Arc<PreparedModuleRelations>,
    summaries: &HashMap<String, Arc<ModuleSummary>>,
    certify: bool,
    root: bool,
) -> Result<ModuleSummary, ModuleCertificationError> {
    let module = &prepared.definition;
    let definition = &prepared.linked().graph;
    let limits = prepared.limits;
    let graph_error = |source| ModuleCertificationError::Graph {
        module: module.name.clone(),
        source,
    };
    let composition_error = |source| certification_error(&module.name, source);
    let mut space = prepared
        .compose(
            crate::GuardedTopology::new(definition, limits).map_err(composition_error)?,
            &prepared.linked().sites,
        )
        .map_err(composition_error)?;
    if certify {
        // Planning consumes its space; presentation keeps only the relation rows.
        let view = space.relation_view();
        let mut plan = std::mem::replace(&mut space, view)
            .plan_readouts()
            .map_err(composition_error)?;
        if root {
            crate::action_dag::hierarchy::planned_action_graph(&mut plan)
                .map_err(composition_error)?;
        }
        prepared.interface_certified.get_or_init(|| ());
    }
    let targets = definition
        .branch_regions()
        .map_err(graph_error)?
        .into_iter()
        .map(|region| region.target)
        .collect::<Vec<_>>();
    let mut canonical = definition.clone_local_definition();
    canonical.replace_local_body(
        definition
            .canonical_true_branch_view()
            .map_err(graph_error)?,
    );
    let canonical_space;
    let (source_space, values) = if let Some(values) = space
        .topology
        .branch_selection_values(&FxHashSet::default())
        .map_err(|source| graph_error(source.into()))?
    {
        (&space, values)
    } else {
        // An unreachable all-true presentation needs a static, branchless space.
        canonical.replace_local_body(
            canonical
                .local_body()
                .project_branches_in_definition(targets.iter().map(|&target| (target, true)))
                .map_err(graph_error)?,
        );
        canonical_space = prepared
            .compose(
                crate::GuardedTopology::new(&canonical, limits).map_err(graph_error)?,
                &prepared.linked().sites,
            )
            .map_err(graph_error)?;
        let values = vec![false; canonical_space.topology.variables.len()];
        (&canonical_space, values)
    };
    let mut summary =
        summarize_space_view(prepared, module, &canonical, source_space, &values, limits)?;
    summary.dependencies = prepared
        .dependencies
        .keys()
        .map(|name| (name.clone(), Arc::clone(&summaries[name])))
        .collect();
    Ok(summary)
}

fn summarize_space_view(
    prepared: &Arc<PreparedModuleRelations>,
    module: &BlockGraph,
    source: &BlockGraph,
    space: &crate::GuardedSurfaceSpace,
    values: &[bool],
    limits: ModuleCertificationLimits,
) -> Result<ModuleSummary, ModuleCertificationError> {
    let graph_error = |source| ModuleCertificationError::Graph {
        module: module.name.clone(),
        source,
    };
    let body = source.fix_shadowed_faces();
    let zx = ZXGraph::from_block_graph_for_analysis(&body)
        .map_err(|source| graph_error(source.into()))?;
    let evaluate = |root| space.topology.diagram.evaluate(root, |index| values[index]);
    let columns = module
        .interface
        .quantum_ports
        .iter()
        .map(|port| zx.node_at(port.position).expect("validated module port").id)
        .collect::<Vec<_>>();
    let projection_limits = ProjectionLimits {
        max_frontier_width: limits.max_frontier_width,
        max_witness_nodes: limits.max_witness_nodes,
    };
    let mut certificate_rows = Vec::new();
    let mut consume = |signed: PhasedPauliString, witness| {
        let boundary = PhasedPauliString::new(
            PauliString::from_terms(
                columns.len(),
                columns
                    .iter()
                    .enumerate()
                    .map(|(target, &source)| (target, signed.paulis.get(source))),
            ),
            signed.phase(),
        );
        certificate_rows.push(SupportedRow {
            signed: boundary,
            support: PositionedSupport::from_paulis(signed.paulis, &zx),
            witness,
        });
    };
    let invalid_support = || {
        invalid(
            &module.name,
            "composed relation has invalid local tensor support",
        )
    };
    let boundary_len = if let Some(compact) =
        space
            .compact_relation(&zx, columns.len(), evaluate)
            .map_err(|error| certification_error(&module.name, error))?
    {
        zx.certify_compact_relation(compact, &columns, projection_limits, |row| {
            consume(row.signed, row.flow_witness);
        })
        .map_err(|error| projection_limit(&module.name, error))?
        .ok_or_else(invalid_support)?
    } else {
        let words = space
            .rows
            .iter()
            .filter(|row| evaluate(row.active))
            .count()
            .checked_mul(zx.total_ids().div_ceil(512))
            .and_then(|blocks| blocks.checked_mul(16));
        if words.is_none_or(|words| words > limits.max_matrix_words) {
            return Err(resource_limit(
                &module.name,
                "dense matrix words",
                words.unwrap_or(usize::MAX),
                limits.max_matrix_words,
            ));
        }
        let rows = space.materialize_relation(&zx, evaluate);
        let phases = zx.external_stabilizer_row_phases(&rows);
        let rows = rows
            .into_iter()
            .zip(phases)
            .map(|(row, phase)| PhasedPauliString::new(row, phase))
            .collect();
        let table = zx
            .projected_external_table_from_rows(&columns, rows, projection_limits)
            .map_err(|error| projection_limit(&module.name, error))?
            .ok_or_else(invalid_support)?;
        for row in table.complete_rows() {
            consume(row.signed, row.flow_witness);
        }
        table.boundary_rows.len()
    };
    Ok(ModuleSummary {
        name: module.name.clone(),
        limits,
        prepared: Arc::clone(prepared),
        dependencies: HashMap::new(),
        ports: module.interface.quantum_ports.clone(),
        boundary_len,
        certificate_rows,
    })
}

fn validate_composite_geometry(
    program: &BlockGraph,
    module: &BlockGraph,
) -> Result<(), ModuleCertificationError> {
    let mut footprint = CompositeFootprint::default();
    let mut next_branch = 0;
    add_module_footprint(
        program,
        module,
        (ModuleOrientation::IDENTITY, IVec3::ZERO),
        "",
        true,
        &mut footprint,
        &mut next_branch,
    )
    .map_err(|source| ModuleCertificationError::Graph {
        module: module.name.clone(),
        source,
    })
}

struct FootprintOrigin {
    definition: String,
    instance_path: String,
    orientation: ModuleOrientation,
}

#[derive(Clone)]
struct FootprintBlock {
    position: IVec3,
    kind: BlockKind,
    branch: Option<usize>,
    origin: Arc<FootprintOrigin>,
    local_position: IVec3,
}

impl FootprintBlock {
    fn materialized_site(&self) -> Arc<crate::MaterializedModuleSite> {
        Arc::new(crate::MaterializedModuleSite {
            definition: self.origin.definition.clone(),
            instance_path: self.origin.instance_path.clone(),
            local_position: self.local_position,
            orientation: self.origin.orientation,
        })
    }
}

#[derive(Default)]
struct CompositeFootprint {
    occupied: HashMap<IVec3, Vec<FootprintBlock>>,
}

impl CompositeFootprint {
    fn add(
        &mut self,
        block: Block,
        branch: Option<usize>,
        origin: &Arc<FootprintOrigin>,
        local_position: IVec3,
    ) -> Result<(), crate::BlockGraphError> {
        let candidate = FootprintBlock {
            position: block.pos(),
            kind: block.kind(),
            branch,
            origin: Arc::clone(origin),
            local_position,
        };
        if let Some(other) = self
            .occupied
            .get(&block.pos())
            .into_iter()
            .flatten()
            .find(|other| {
                other.position == block.pos() && !mutually_exclusive(branch, other.branch)
            })
        {
            return Err(crate::BlockGraphError::ModuleBlockOverlap {
                position: block.pos(),
                first: other.materialized_site(),
                second: candidate.materialized_site(),
            });
        }
        let positions = block.checked_reserved_positions()?;
        for &position in &positions {
            if let Some(other) = self
                .occupied
                .get(&position)
                .into_iter()
                .flatten()
                .find(|other| {
                    !mutually_exclusive(branch, other.branch)
                        && !candidate.kind.allows_reserved_overlap(
                            candidate.position,
                            other.kind,
                            other.position,
                            position,
                        )
                })
            {
                return Err(crate::BlockGraphError::ModuleBlockOverlap {
                    position,
                    first: other.materialized_site(),
                    second: candidate.materialized_site(),
                });
            }
        }
        for position in positions {
            self.occupied
                .entry(position)
                .or_default()
                .push(candidate.clone());
        }
        Ok(())
    }
}

fn mutually_exclusive(left: Option<usize>, right: Option<usize>) -> bool {
    left.is_some() && left == right
}

fn add_module_footprint(
    program: &BlockGraph,
    definition: &BlockGraph,
    transform: (ModuleOrientation, IVec3),
    instance_path: &str,
    include_ports: bool,
    footprint: &mut CompositeFootprint,
    next_branch: &mut usize,
) -> Result<(), crate::BlockGraphError> {
    let definitions = program
        .modules()
        .map(|module| (module.name.as_str(), module))
        .collect::<HashMap<_, _>>();
    let mut pending = vec![(
        definition,
        transform,
        instance_path.to_string(),
        include_ports,
    )];
    while let Some((definition, (orientation, translation), instance_path, include_ports)) =
        pending.pop()
    {
        let origin = Arc::new(FootprintOrigin {
            definition: definition.name.clone(),
            instance_path: instance_path.to_string(),
            orientation,
        });
        definition
            .copy_local_geometry()
            .with_orientation_lenient(orientation)?;
        let regions = definition.local_body().branch_regions()?;
        let shown = regions
            .iter()
            .flat_map(|region| region.shown_arm().blocks().map(Block::pos))
            .collect::<FxHashSet<_>>();
        for block in definition
            .local_body()
            .blocks()
            .filter(|block| !shown.contains(&block.pos()))
            .filter(|block| include_ports || !block.kind().is_port())
        {
            footprint.add(
                crate::graph::oriented_block(block, orientation)?.try_with_shift(translation)?,
                None,
                &origin,
                block.pos(),
            )?;
        }
        for region in regions {
            let branch = *next_branch;
            *next_branch += 1;
            for block in region.on_false().blocks().chain(region.on_true().blocks()) {
                footprint.add(
                    crate::graph::oriented_block(block, orientation)?
                        .try_with_shift(translation)?,
                    Some(branch),
                    &origin,
                    block.pos(),
                )?;
            }
        }
        for instance in definition.instances.iter().rev() {
            let child_translation =
                orientation.try_transform_position(instance.translation, translation)?;
            let child_orientation = orientation.then(instance.rotation);
            let child_path = qualified_name(&instance_path, &instance.name);
            pending.push((
                definitions[instance.definition.as_str()],
                (child_orientation, child_translation),
                child_path,
                false,
            ));
        }
    }
    Ok(())
}

fn geometry_bind_seam(
    endpoint: &InstancePort,
    block: IVec3,
    hadamard: bool,
    children: &HashMap<&str, (&ModuleInstance, &ModuleGeometry<'_>)>,
) -> Result<BindSeam, ModuleError> {
    let child = validated_port(children, endpoint);
    let mut signature = child.signature;
    signature.hadamard ^= hadamard;
    Ok(BindSeam {
        block,
        endpoint: child
            .instance
            .try_transform_position(child.port.position)
            .map_err(|source| {
                program_geometry_error(
                    &child.instance.name,
                    ModuleCertificationError::Graph {
                        module: child.instance.name.clone(),
                        source,
                    },
                )
            })?,
        signature,
    })
}

fn geometry_direct_seam(
    output: &InstancePort,
    input: &InstancePort,
    hadamard: bool,
    children: &HashMap<&str, (&ModuleInstance, &ModuleGeometry<'_>)>,
    module: &str,
) -> Result<(), ModuleCertificationError> {
    let output = validated_port(children, output);
    let input = validated_port(children, input);
    let hadamard = output.signature.hadamard ^ hadamard ^ input.signature.hadamard;
    let output_pos = exposed_position(output.instance, output.port, output.signature)?;
    let input_pos = exposed_position(input.instance, input.port, input.signature)?;
    let direction = Direction::iter()
        .find(|direction| {
            checked_add_position(output_pos, direction.to_ivec3()).ok() == Some(input_pos)
        })
        .ok_or_else(|| invalid(module, "direct pipe endpoints are not adjacent"))?;
    if direction != output.signature.direction.negate() || direction != input.signature.direction {
        return Err(invalid(
            module,
            "direct pipe faces point in different directions",
        ));
    }
    output
        .signature
        .check_spatial_height(input.signature.spatial_height, module)?;
    if !compatible_bases(
        output.signature.interior_bases,
        input.signature.interior_bases,
        direction.as_udirection(),
        hadamard,
    ) {
        return Err(invalid(module, "direct pipe face bases are incompatible"));
    }
    Ok(())
}

fn validated_port<'a>(
    children: &HashMap<&str, (&'a ModuleInstance, &'a ModuleGeometry<'_>)>,
    endpoint: &InstancePort,
) -> PortGeometry<'a> {
    let &(instance, geometry) = children
        .get(endpoint.instance.as_str())
        .expect("program validation resolved the child instance");
    let index = geometry
        .ports
        .iter()
        .position(|port| port.name == endpoint.port)
        .expect("program validation resolved the child port");
    PortGeometry {
        instance,
        port: &geometry.ports[index],
        signature: geometry.signatures[index].with_orientation(instance.orientation()),
    }
}

fn exposed_position(
    instance: &ModuleInstance,
    port: &QuantumPort,
    signature: ModulePortSignature,
) -> Result<IVec3, ModuleCertificationError> {
    instance
        .try_transform_position(port.position)
        .and_then(|position| checked_add_position(position, signature.direction.to_ivec3()))
        .map_err(|error| ModuleCertificationError::Graph {
            module: instance.name.clone(),
            source: error,
        })
}

fn validate_bind_faces(
    module: &BlockGraph,
    binds: &[BindSeam],
) -> Result<(), ModuleCertificationError> {
    let mut used = FxHashSet::default();
    let mut rotation_corners = FxHashSet::default();
    for bind in binds {
        let direction = bind.signature.direction;
        let block = module
            .get_block(bind.block)
            .expect("validated parent anchor");
        if let BlockKind::PatchRotation(kind) = block.kind()
            && kind.is_planar()
        {
            if !kind.planar_exposes_face(bind.block, bind.endpoint, direction) {
                return Err(invalid(
                    &module.name,
                    "bind reaches a closed face of a planar rotation",
                ));
            }
            if !module.neighbor_positions(bind.endpoint).is_empty()
                || !rotation_corners.insert(bind.endpoint)
            {
                return Err(invalid(
                    &module.name,
                    "a planar rotation corner accepts one pipe",
                ));
            }
        } else if block.endpoint_for_direction(direction) != bind.endpoint
            || (direction.is_spatial()
                && (block.kind().is_walking() || block.kind().is_patch_rotation()))
        {
            return Err(invalid(&module.name, "bind reaches a closed block face"));
        }
        if block.kind().is_patch_rotation()
            && !block.kind().is_planar_rotation()
            && bind.endpoint == bind.block
            && bind.signature.hadamard
        {
            return Err(invalid(
                &module.name,
                "Hadamard bind at axial rotation start",
            ));
        }
        let neighbor =
            checked_add_position(bind.endpoint, direction.to_ivec3()).map_err(|source| {
                ModuleCertificationError::Graph {
                    module: module.name.clone(),
                    source,
                }
            })?;
        if module
            .local_body()
            .has_pipe_between(bind.endpoint, neighbor)
        {
            return Err(invalid(&module.name, "bind reuses an authored pipe face"));
        }
        if !used.insert((bind.endpoint, direction)) {
            return Err(invalid(&module.name, "two binds reuse one block face"));
        }
    }
    Ok(())
}

fn validate_bind_bases(
    module: &BlockGraph,
    body: &BlockGraph,
    binds: &[BindSeam],
) -> Result<(), ModuleCertificationError> {
    for bind in binds {
        let mut pipe = Pipe::new(bind.endpoint, bind.signature.direction);
        if bind.signature.hadamard {
            pipe = pipe.with_hadamard();
        }
        let parent_bases = body.infer_pipe_endpoint_face_bases(&pipe, bind.endpoint);
        let parent_height = body
            .get_endpoint_block(bind.block)
            .and_then(Block::spatial_height);
        bind.signature
            .check_spatial_height(parent_height, &module.name)?;
        if !compatible_bases(
            parent_bases,
            bind.signature.interior_bases,
            bind.signature.direction.as_udirection(),
            bind.signature.hadamard,
        ) {
            return Err(invalid(&module.name, "bind face bases are incompatible"));
        }
    }
    Ok(())
}

fn parent_signatures(
    module: &BlockGraph,
    body: &BlockGraph,
    binds: &[BindSeam],
) -> Result<Vec<ModulePortSignature>, ModuleCertificationError> {
    module
        .interface
        .quantum_ports
        .iter()
        .map(|port| {
            let local = module.local_body().neighbor_positions(port.position);
            let bound = binds
                .iter()
                .filter(|bind| bind.block == port.position)
                .collect::<Vec<_>>();
            match (local.as_slice(), bound.as_slice()) {
                ([_], []) => port_signature(&module.name, body, port.position),
                ([], [bind]) => Ok(bind.signature),
                _ => Err(invalid(
                    &module.name,
                    "each exported Port must have one local or bound pipe",
                )),
            }
        })
        .collect()
}

fn port_signature(
    module: &str,
    body: &BlockGraph,
    position: IVec3,
) -> Result<ModulePortSignature, ModuleCertificationError> {
    let neighbors = body.neighbor_positions(position);
    let [neighbor] = neighbors.as_slice() else {
        return Err(invalid(module, "module Port must have one pipe"));
    };
    let pipe = body
        .get_pipe(position, *neighbor)
        .expect("neighbor position names the incident pipe");
    let direction = pipe
        .direction_from(position)
        .expect("incident pipe endpoint");
    Ok(ModulePortSignature {
        direction,
        hadamard: pipe.is_hadamard(),
        interior_bases: body.infer_pipe_endpoint_face_bases(pipe, *neighbor),
        spatial_height: body
            .get_endpoint_block(*neighbor)
            .and_then(Block::spatial_height),
    })
}

fn compatible_bases(
    left: [Option<Basis>; 3],
    right: [Option<Basis>; 3],
    pipe_axis: UDirection,
    hadamard: bool,
) -> bool {
    (0..3)
        .filter(|&axis| axis != pipe_axis.index())
        .all(|axis| {
            !matches!(
                (left[axis], right[axis]),
                (Some(left), Some(right)) if (left != right) ^ hadamard
            )
        })
}

fn invalid(module: &str, message: &str) -> ModuleCertificationError {
    ModuleCertificationError::InvalidConnection {
        module: module.to_string(),
        message: message.to_string(),
    }
}

#[cfg(test)]
mod certificate_tests {
    use super::*;
    use crate::GalleryItem;

    #[test]
    fn flat_source_limit_counts_cube_height_before_geometry_work() {
        let graph = crate::parse_blog_to_graph("BLOG 1.0\n0: ZXZ [0,0,0] height=4d\n").unwrap();
        let limits = ModuleCertificationLimits {
            max_expanded_blocks: 1,
            max_occupied_cells: 3,
            ..ModuleCertificationLimits::UNLIMITED
        };
        assert!(matches!(
            graph.validate_resource_limits(limits),
            Err(crate::BlockGraphError::Stabilizer(
                crate::StabilizerError::ResourceLimited {
                    phase: "occupied footprint cells",
                    observed: 4,
                    limit: 3,
                }
            ))
        ));
        graph
            .validate_resource_limits(ModuleCertificationLimits {
                max_occupied_cells: 4,
                ..limits
            })
            .unwrap();
    }

    #[test]
    fn shallower_sibling_preserves_queued_dependency_levels() {
        let wire = "in input: data = 0\nout output: data = 2\n
            0: Port [0,0,-1] role=input\n1: XZZ [0,0,0]\n2: Port [0,0,1] role=output\n
            0 -> +Z\n1 -> +Z\n";
        let program = crate::parse_inline_graph(&format!(
            "BLOG 1.0\nmodule Wire {{\n{wire}}}\nmodule Late {{\n{wire}}}\n
            module Nested {{
                in input: data = 0\nout output: data = 2
                0: Port [0,0,-1] role=input\n2: Port [0,0,1] role=output
                wire: Wire @ [0,0,0]
                0 -> wire.input\nwire.output -> 2
            }}
            module main {{
                in input: data = 0\nout output: data = 2
                0: Port [0,0,-1] role=input\n2: Port [0,0,2] role=output
                nested: Nested @ [0,0,0]
                late: Late @ [0,0,1]
                0 -> nested.input\nnested.output -> late.input\nlate.output -> 2
            }}"
        ))
        .unwrap();
        for jobs in [1, 2] {
            let summary = program
                .summarize_root_with_jobs(
                    ModuleCertificationLimits::DEFAULT,
                    NonZeroUsize::new(jobs).unwrap(),
                )
                .unwrap();
            assert_eq!(summary.boundary_rows().len(), 2);
            assert!(summary.definition("Nested").is_some());
            assert!(summary.definition("Late").is_some());
        }
    }

    #[test]
    fn classical_parent_action_keeps_independent_connectors_within_frontier_limit() {
        let program = crate::parse_inline_graph(
            "BLOG 1.0\nmodule Wire {\n\
             in input: data = 0\nout output: data = 2\n\
             0: Port [0,0,-1]\n1: ZXZ [0,0,0]\n2: Port [0,0,1]\n\
             0 -> +Z\n1 -> +Z\n}\nmodule main {\n\
             in a: data = 10\nout a_out: data = 11\n\
             in b: data = 12\nout b_out: data = 13\nin enable\nout done = flag\n\
             a: Wire @ [0,0,0]\nb: Wire @ [2,0,0]\n\
             10: Port [0,0,-1] role=input\n11: Port [0,0,1] role=output\n\
             12: Port [2,0,-1] role=input\n13: Port [2,0,1] role=output\n\
             10 -> a.input\na.output -> 11\n12 -> b.input\nb.output -> 13\n\
             flag = enable | !enable\n}\n",
        )
        .unwrap();
        let summary = program
            .summarize_root(ModuleCertificationLimits {
                max_frontier_width: 6,
                ..ModuleCertificationLimits::DEFAULT
            })
            .unwrap();
        assert_eq!(summary.quantum_ports().len(), 4);
    }

    #[test]
    fn leaf_certificate_preserves_signed_rows() {
        let mut phases = FxHashSet::default();
        for item in [
            GalleryItem::CCZInjectedAnd,
            GalleryItem::CCZInjectedMaj,
            GalleryItem::UMA,
        ] {
            let program = item.build();
            let summary = program
                .summarize_root(ModuleCertificationLimits::UNLIMITED)
                .unwrap();
            let graph = program.materialize_root_graph().unwrap();
            let zx = ZXGraph::try_from(&graph).unwrap();
            for row in &summary.certificate_rows {
                let paulis = materialize_summary_row(
                    &row.signed.paulis,
                    &row.support,
                    &summary.ports,
                    &zx,
                    Ok,
                    summary.name(),
                )
                .unwrap();
                let witnessed = zx.flow_witness_replayer()(&row.witness, &paulis).unwrap();
                assert_eq!(witnessed.phase(), row.signed.phase(), "{item:?} witness");
                assert_eq!(
                    witnessed.phase(),
                    zx.external_stabilizer_row_phases(&[paulis])[0],
                    "{item:?} certificate"
                );
                phases.insert(witnessed.phase());
            }
        }
        assert_eq!(phases, FxHashSet::from_iter([0, 2]));
    }

    #[test]
    fn composed_adder_rejects_unavailable_causal_readout() {
        let program = crate::BlockGraph::from_text(bloq_test::ONE_BIT_ADDER_SOURCE).unwrap();
        program.validate_source().unwrap();
        for result in [
            program.validate(),
            program.stabilizers().map(drop),
            program.analyze_action_graph().map(drop),
        ] {
            assert!(
                matches!(
                    result,
                    Err(crate::BlockGraphError::Stabilizer(
                        crate::StabilizerError::UnavailableControlParity { ref mvar, .. }
                    )) if mvar == "uma__m_ikprime"
                ),
                "{result:?}"
            );
        }
        GalleryItem::ThreeBitAdder.build().validate().unwrap();
    }

    #[test]
    fn composed_adder_certificate_matches_flat_row_space() {
        let program = crate::BlockGraph::from_text(bloq_test::ONE_BIT_ADDER_SOURCE).unwrap();
        let summary = program
            .summarize_root(ModuleCertificationLimits::UNLIMITED)
            .unwrap();
        let graph = program
            .materialize_root_graph()
            .unwrap()
            .canonical_true_branch_view()
            .unwrap();
        let offset = IVec3::new(0, 0, -*graph.spans().unwrap().2.start());
        let graph = graph.with_zero_min_z().unwrap().fix_shadowed_faces();
        let zx = ZXGraph::try_from(&graph).unwrap();

        let composed = summary
            .certificate_rows
            .iter()
            .map(|row| {
                materialize_summary_row(
                    &row.signed.paulis,
                    &row.support,
                    &summary.ports,
                    &zx,
                    |position| checked_add_position(position, offset),
                    summary.name(),
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let flat = zx.to_external_generator_table();
        let composed_rank = crate::zx::reduce_to_basis(&composed, zx.total_ids()).len();
        let flat_rank = crate::zx::reduce_to_basis(&flat, zx.total_ids()).len();
        let mut combined = composed;
        combined.extend(flat);
        let combined_rank = crate::zx::reduce_to_basis(&combined, zx.total_ids()).len();

        assert_eq!(composed_rank, flat_rank);
        assert_eq!(combined_rank, flat_rank);
    }

    #[test]
    fn adaptive_summary_does_not_require_global_readout_presentation() {
        let summary = GalleryItem::ThreeBitAdder
            .build()
            .summarize_root(ModuleCertificationLimits::DEFAULT)
            .unwrap();
        assert!(summary.boundary_rows().len() > 0);
    }

    #[test]
    fn equal_parent_fingerprints_cannot_reuse_a_different_child() {
        let source = "BLOG 1.0
module Leaf {
  0: ZXZ [0,0,0]
}
module Wrapper {
  leaf: Leaf @ [0,0,0]
}
module main {
  nested: Wrapper @ [0,0,0]
}";
        let limits = ModuleCertificationLimits::DEFAULT;
        let old = BlockGraph::from_text(source)
            .unwrap()
            .prepare_module_relations_with_cache(limits, NonZeroUsize::MIN, |_| None)
            .unwrap();
        let changed = BlockGraph::from_text(&source.replace("ZXZ", "XZX")).unwrap();
        let keys = changed.module_definition_cache_keys();
        // Force a hit in the fingerprint index without changing the old
        // parent's dependency. Only exact child identity can reject it.
        let mut wrapper = Arc::try_unwrap(old)
            .unwrap()
            .dependencies
            .remove("Wrapper")
            .unwrap();
        let key = &keys["Wrapper"];
        Arc::get_mut(&mut wrapper)
            .unwrap()
            .implementation_key
            .clone_from(key);
        let fresh = changed
            .prepare_module_relations_with_cache(limits, NonZeroUsize::MIN, |candidate| {
                (candidate == key).then(|| Arc::clone(&wrapper))
            })
            .unwrap();
        assert!(!Arc::ptr_eq(&fresh.dependencies["Wrapper"], &wrapper));
        let direct = crate::flatten_module_definition(&changed, changed.root(), "").unwrap();
        assert_eq!(
            fresh.linked().graph.to_blog_text(),
            direct.graph.to_blog_text()
        );
        assert_eq!(fresh.linked().sites, direct.sites);
        assert_eq!(
            fresh.linked().sites[&IVec3::ZERO].instance_path,
            "nested__leaf"
        );
    }

    #[test]
    fn postorder_linking_preserves_scoped_bindings_and_hidden_exports() {
        let graph = BlockGraph::from_text(
            "BLOG 1.0
module Producer {
  out fire = t
  0: ZXZ [0,0,0]
  m = measure 0
  t = !m
}
module Consumer {
  in enable
  discard if enable
}
module Pair {
  out fire = p.fire
  p: Producer @ [0,0,0]
  c: Consumer @ [0,0,0]
  p.fire => c.enable
}
module Wrapper {
  hidden: Pair @ [0,0,0]
}
module main {
  a: Wrapper @ [0,0,0]
  b: Wrapper @ [3,0,0] rotate Z 90
}",
        )
        .unwrap();
        let direct = crate::flatten_module_definition(&graph, graph.root(), "").unwrap();
        let prepared = graph
            .prepare_module_relations_with_cache(
                ModuleCertificationLimits::DEFAULT,
                NonZeroUsize::MIN,
                |_| None,
            )
            .unwrap();
        let linked = prepared.linked();
        assert_eq!(linked.graph.to_blog_text(), direct.graph.to_blog_text());
        assert_eq!(linked.action_scopes, direct.action_scopes);
        assert_eq!(linked.sites, direct.sites);
        assert!(
            prepared.dependencies["Wrapper"]
                .linked()
                .bit_outputs
                .is_empty()
        );
    }

    #[test]
    fn preparation_validates_before_consulting_shared_definition_cache() {
        let mut program = crate::parse_inline_graph(
            "BLOG 1.0\nmodule Child {\n0: ZXZ [0,0,0]\n}\n\
             module main {\nchild: Child @ [0,0,0]\n}\n",
        )
        .unwrap();
        program.instances[0].definition = "Missing".into();
        let error = program
            .prepare_module_relations_with_cache(
                ModuleCertificationLimits::DEFAULT,
                NonZeroUsize::MIN,
                |_| panic!("invalid source must not reach the cache"),
            )
            .unwrap_err();
        assert!(error.to_string().contains("Missing"), "{error}");
    }
}
