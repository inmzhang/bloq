//! Logical ZX simplification and deterministic two-dimensional routing.
//!
//! Vertex identities in the geometry are local to the attached QuiZX graph.
//! Coordinates use layout units. The editor handles viewport projection.

use bloq_graph::verify::{LogicalVerifier, QuizxGraph};
use bloq_graph::{BlockGraph, CancellationToken};
use bloq_ir::visualization::layout;
use eyre::{ContextCompat, WrapErr};
use glam::Vec2;
use quizx::graph::{EType, GraphLike, V};
use std::collections::{HashMap, HashSet};

/// Display geometry is derived once from topology, without changing the signed
/// diagram, scalar, coordinates, or ordered tensor boundaries.
#[derive(Clone, Debug)]
pub struct SimplifiedZxView {
    /// Signed diagram and ordered logical boundaries.
    pub graph: QuizxGraph,
    /// Layout center of each vertex.
    pub positions: HashMap<V, Vec2>,
    /// Routed edges in stable drawing order.
    pub edges: Vec<SimplifiedEdge>,
    /// Minimum and maximum corners, including padding.
    pub bounds: [Vec2; 2],
}

/// One routed wire with its optional Hadamard decoration.
#[derive(Clone, Debug, PartialEq)]
pub struct SimplifiedEdge {
    /// Endpoints in the diagram.
    pub vertices: [V; 2],
    /// Start, control point and end of a quadratic Bézier curve.
    pub points: [Vec2; 3],
    /// Whether this wire applies a Hadamard.
    pub hadamard: bool,
    /// Position of the decoration when present.
    pub marker: Vec2,
}

impl SimplifiedEdge {
    /// Sample the route at a parameter between zero and one.
    pub fn point(&self, t: f32) -> Vec2 {
        quadratic_point(self.points, t)
    }
}

impl SimplifiedZxView {
    /// Lay out an already simplified diagram, preserving its scalar and boundary order.
    pub fn new(graph: QuizxGraph) -> Self {
        let mut vertices: Vec<_> = graph.vertices().collect();
        vertices.sort_unstable_by(|&lhs, &rhs| {
            let a = graph.coord(lhs);
            let b = graph.coord(rhs);
            a.x.total_cmp(&b.x)
                .then_with(|| a.y.total_cmp(&b.y))
                .then_with(|| lhs.cmp(&rhs))
        });
        let index: HashMap<_, _> = vertices
            .iter()
            .enumerate()
            .map(|(i, &vertex)| (vertex, i as u32))
            .collect();
        let nodes: Vec<_> = (0..vertices.len() as u32)
            .map(|i| (i, (32.0, 32.0)))
            .collect();
        // ZX edges are undirected. Orient only the layout copy by stable source
        // coordinates; the original edge types and tensor boundary order stay put.
        let edges: Vec<_> = graph
            .edges()
            .map(|(a, b, _)| (index[&a].min(index[&b]), index[&a].max(index[&b])))
            .collect();
        let layout = layout::compute_relative(&nodes, &edges, 28.0);
        let positions: HashMap<_, _> = vertices
            .iter()
            .map(|&vertex| {
                let (x, y) = layout.positions[&index[&vertex]];
                (vertex, Vec2::new(x + 16.0, y + 16.0))
            })
            .collect();
        let mut graph_edges: Vec<_> = graph.edges().collect();
        graph_edges.sort_unstable_by_key(|&(a, b, _)| (a.min(b), a.max(b)));
        let mut edges = Vec::with_capacity(graph_edges.len());
        let mut routes = Vec::with_capacity(graph_edges.len());
        for (a, b, kind) in graph_edges {
            let points = route_simplified_edge(a, b, &positions, &routes);
            let hadamard = kind == EType::H;
            edges.push(SimplifiedEdge {
                vertices: [a, b],
                points,
                hadamard,
                marker: quadratic_point(points, 0.5),
            });
            routes.push(sample_simplified_edge(points));
        }
        for index in 0..edges.len() {
            let (previous, remaining) = edges.split_at_mut(index);
            let edge = &mut remaining[0];
            if edge.hadamard {
                edge.marker =
                    simplified_hadamard_position(edge.points, &positions, previous, &routes);
            }
        }
        Self::from_parts(graph, positions, edges)
    }

    fn from_parts(
        graph: QuizxGraph,
        positions: HashMap<V, Vec2>,
        edges: Vec<SimplifiedEdge>,
    ) -> Self {
        let mut min = Vec2::splat(f32::INFINITY);
        let mut max = Vec2::splat(f32::NEG_INFINITY);
        for &point in positions
            .values()
            .chain(edges.iter().flat_map(|edge| &edge.points))
        {
            min = min.min(point);
            max = max.max(point);
        }
        if positions.is_empty() {
            min = Vec2::splat(-0.5);
            max = Vec2::splat(0.5);
        }
        let padding = Vec2::splat(32.0);
        Self {
            graph,
            positions,
            edges,
            bounds: [min - padding, max + padding],
        }
    }
}

fn route_simplified_edge(
    a: V,
    b: V,
    positions: &HashMap<V, Vec2>,
    routes: &[[Vec2; 25]],
) -> [Vec2; 3] {
    let start = positions[&a];
    let end = positions[&b];
    let middle = start.lerp(end, 0.5);
    let delta = end - start;
    let normal = Vec2::new(-delta.y, delta.x).normalize_or_zero();
    let mut best = [start, middle, end];
    let mut best_clearance = f32::NEG_INFINITY;
    let mut clear_route = None;
    let span = positions
        .values()
        .map(|position| position.distance(middle))
        .fold(delta.length(), f32::max);
    // Coarse fixed bends miss clear lanes, even in the one-bit adder. Search
    // both sides in small steps, with the reach set by this diagram's extent.
    // ponytail: one quadratic per wire; use obstacle routing only if adversarial
    // placements exhaust these lanes. Nonplanar graphs still need crossings.
    let bends = (span * 2.0 / 16.0).ceil() as usize;
    for index in 0..=bends * 2 {
        let bend = index.div_ceil(2) as f32 * 16.0 * if index % 2 == 0 { -1.0 } else { 1.0 };
        let points = [start, middle + normal * bend, end];
        let samples = sample_simplified_edge(points);
        let clearance = positions
            .iter()
            .filter(|(vertex, _)| **vertex != a && **vertex != b)
            .map(|(_, &position)| {
                samples
                    .windows(2)
                    .map(|segment| distance_to_segment(position, segment[0], segment[1]))
                    .fold(f32::INFINITY, f32::min)
            })
            .fold(f32::INFINITY, f32::min);
        // The curve lies within this distance of its sampled chords. Account
        // for it so larger bends cannot slip through a node between samples.
        if clearance - bend.abs() / (2.0 * 24.0_f32.powi(2)) >= 20.0 {
            clear_route.get_or_insert(points);
            if !simplified_routes_overlap(&samples, routes) {
                return points;
            }
        }
        if clearance > best_clearance {
            best = points;
            best_clearance = clearance;
        }
    }
    clear_route.unwrap_or(best)
}

fn sample_simplified_edge(points: [Vec2; 3]) -> [Vec2; 25] {
    std::array::from_fn(|index| quadratic_point(points, index as f32 / 24.0))
}

/// Crossing wires are fine; a long nearly parallel overlap hides one wire.
fn simplified_routes_overlap(samples: &[Vec2; 25], routes: &[[Vec2; 25]]) -> bool {
    samples.windows(2).any(|segment| {
        let middle = segment[0].lerp(segment[1], 0.5);
        if middle.distance(samples[0]) < 20.0 || middle.distance(samples[24]) < 20.0 {
            return false;
        }
        let direction = (segment[1] - segment[0]).normalize_or_zero();
        routes.iter().any(|route| {
            if middle.distance(route[0]) < 20.0 || middle.distance(route[24]) < 20.0 {
                return false;
            }
            route.windows(2).any(|previous| {
                direction
                    .dot((previous[1] - previous[0]).normalize_or_zero())
                    .abs()
                    > 0.995
                    && distance_to_segment(middle, previous[0], previous[1]) < 3.0
            })
        })
    })
}

fn simplified_hadamard_position(
    points: [Vec2; 3],
    positions: &HashMap<V, Vec2>,
    edges: &[SimplifiedEdge],
    routes: &[[Vec2; 25]],
) -> Vec2 {
    // PyZX also shifts Hadamard boxes along diagonal wires. Prefer positions
    // clear of spiders and other boxes, without changing the wire's type.
    let mut best = quadratic_point(points, 0.5);
    let mut best_clearance = f32::NEG_INFINITY;
    let candidates = [0.5, 0.4, 0.6]
        .into_iter()
        .chain((1..20).flat_map(|index| [0.5 - index as f32 * 0.02, 0.5 + index as f32 * 0.02]));
    for t in candidates {
        let point = quadratic_point(points, t);
        let clearance = positions
            .values()
            .map(|&position| point.distance(position) - 25.0)
            .chain(edges.iter().filter(|edge| edge.hadamard).map(|edge| {
                (point.x - edge.marker.x)
                    .abs()
                    .max((point.y - edge.marker.y).abs())
                    - 12.0
            }))
            .chain(
                routes
                    .iter()
                    .filter(|route| route[0] != points[0] || route[24] != points[2])
                    .flat_map(|route| {
                        route
                            .windows(2)
                            .map(|segment| distance_to_segment(point, segment[0], segment[1]) - 8.0)
                    }),
            )
            .fold(f32::INFINITY, f32::min);
        if clearance >= 0.0 {
            return point;
        }
        if clearance > best_clearance {
            best = point;
            best_clearance = clearance;
        }
    }
    best
}

fn quadratic_point([a, control, b]: [Vec2; 3], t: f32) -> Vec2 {
    a.lerp(control, t).lerp(control.lerp(b, t), t)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ZxWorkerView {
    graph: String,
    vertices: Vec<([f64; 2], [f32; 2])>,
    edges: Vec<(usize, usize, [f32; 2], [f32; 2])>,
}

/// Transfer prepared geometry to the UI thread for immediate drawing.
///
/// # Errors
///
/// The QuiZX graph or its geometry could not be serialized.
pub fn encode_zx_worker_view(view: &SimplifiedZxView) -> eyre::Result<String> {
    let mut graph = view.graph.clone();
    let vertices: Vec<_> = graph.vertices().collect();
    let indexes: HashMap<_, _> = vertices.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let vertices = vertices
        .into_iter()
        .map(|vertex| {
            let coord = graph.coord(vertex);
            // QuiZX's JSON reader renumbers vertices. The transport copy carries
            // identity in coordinates; decoding restores the original coordinates.
            graph.set_coord(vertex, (indexes[&vertex] as f64, 0.0));
            ([coord.x, coord.y], view.positions[&vertex].into())
        })
        .collect();
    let edges = view
        .edges
        .iter()
        .map(|edge| {
            (
                indexes[&edge.vertices[0]],
                indexes[&edge.vertices[1]],
                edge.points[1].into(),
                edge.marker.into(),
            )
        })
        .collect();
    Ok(serde_json::to_string(&ZxWorkerView {
        graph: quizx::json::encode_graph(&graph)?,
        vertices,
        edges,
    })?)
}

/// Decode a routed diagram, validating every coordinate and wire endpoint.
///
/// # Errors
///
/// Rejects malformed graphs and inconsistent or non-finite layout data.
pub fn decode_zx_worker_view(source: &str) -> eyre::Result<SimplifiedZxView> {
    let source: ZxWorkerView = serde_json::from_str(source)?;
    let mut graph: QuizxGraph = quizx::json::decode_graph(&source.graph)?;
    eyre::ensure!(
        graph.num_vertices() == source.vertices.len(),
        "ZX geometry vertex count differs"
    );
    eyre::ensure!(
        graph.num_edges() == source.edges.len(),
        "ZX geometry edge count differs"
    );
    let mut positions = HashMap::with_capacity(source.vertices.len());
    let mut vertices = HashMap::with_capacity(source.vertices.len());
    for vertex in graph.vertices().collect::<Vec<_>>() {
        let coord = graph.coord(vertex);
        let index = coord.x as usize;
        eyre::ensure!(
            coord.x == index as f64 && coord.y == 0.0,
            "ZX geometry has an invalid vertex index"
        );
        let &(original, position) = source
            .vertices
            .get(index)
            .wrap_err("ZX geometry omits a vertex")?;
        eyre::ensure!(
            original.into_iter().all(f64::is_finite) && position.into_iter().all(f32::is_finite),
            "ZX geometry has non-finite coordinates"
        );
        eyre::ensure!(
            vertices.insert(index, vertex).is_none(),
            "ZX geometry repeats a vertex"
        );
        graph.set_coord(vertex, (original[0], original[1]));
        positions.insert(vertex, Vec2::from(position));
    }
    let mut edges = Vec::with_capacity(source.edges.len());
    let mut seen = HashSet::with_capacity(source.edges.len());
    for (a, b, control, marker) in source.edges {
        eyre::ensure!(
            control.into_iter().chain(marker).all(f32::is_finite),
            "ZX geometry has non-finite wire coordinates"
        );
        let a = *vertices
            .get(&a)
            .wrap_err("ZX geometry has an unknown wire endpoint")?;
        let b = *vertices
            .get(&b)
            .wrap_err("ZX geometry has an unknown wire endpoint")?;
        eyre::ensure!(
            graph.connected(a, b) && seen.insert((a.min(b), a.max(b))),
            "ZX geometry has a missing or repeated wire"
        );
        edges.push(SimplifiedEdge {
            vertices: [a, b],
            points: [positions[&a], Vec2::from(control), positions[&b]],
            hadamard: graph.edge_type(a, b) == EType::H,
            marker: Vec2::from(marker),
        });
    }
    let view = SimplifiedZxView::from_parts(graph, positions, edges);
    eyre::ensure!(
        view.bounds.iter().all(|corner| corner.is_finite())
            && (view.bounds[1] - view.bounds[0]).is_finite(),
        "ZX geometry bounds are non-finite"
    );
    Ok(view)
}

/// Simplify the sampled logical diagram for a chosen seed.
///
/// # Errors
///
/// The graph cannot be verified or the sampled branch was rejected.
pub fn simplified_zx_graph(graph: &BlockGraph, seed: u64) -> eyre::Result<QuizxGraph> {
    simplified_zx_graph_with_cancellation(graph, seed, &CancellationToken::new())
}

/// Simplify a sampled diagram with cooperative cancellation.
///
/// # Errors
///
/// Returns a verifier diagnostic or the cancellation error.
pub fn simplified_zx_graph_with_cancellation(
    graph: &BlockGraph,
    seed: u64,
    cancellation: &CancellationToken,
) -> eyre::Result<QuizxGraph> {
    cancellation.run(|| {
        let verifier = LogicalVerifier::new(graph).wrap_err("build logical ZX graph")?;
        cancellation.check()?;
        let (_, diagram) = verifier
            .sample_with_seed(seed)
            .wrap_err("presample logical measurements")?;
        cancellation.check()?;
        let mut graph = diagram.wrap_err("sampled branch was rejected; resample")?;
        // QuiZX's complete rewrite includes a private gadget pass; retain that
        // algorithm and check around it rather than changing the simplification.
        quizx::simplify::full_simp(&mut graph);
        cancellation.check()?;
        Ok(graph)
    })
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ZxWorkerSource {
    blog: String,
    inputs: Vec<String>,
    false_arms: Vec<String>,
}

/// Serialize the visible graph with external inputs and branch choices.
///
/// # Errors
///
/// The graph metadata could not be serialized.
pub fn encode_zx_worker_source(graph: &BlockGraph) -> eyre::Result<String> {
    Ok(serde_json::to_string(&ZxWorkerSource {
        blog: graph.to_blog_body_text(),
        inputs: graph.action_graph().inputs().map(str::to_owned).collect(),
        false_arms: graph
            .branch_definitions()
            .iter()
            .filter(|branch| !branch.shown_true())
            .map(|branch| branch.name.clone())
            .collect(),
    })?)
}

/// Restore the graph, external inputs and branch choices for simplification.
///
/// # Errors
///
/// The metadata or BLOG graph could not be decoded.
pub fn decode_zx_worker_source(source: &str) -> eyre::Result<BlockGraph> {
    let source: ZxWorkerSource = serde_json::from_str(source)?;
    // BLOG text omits external Boolean declarations. Restore them exactly as
    // browser sessions do, before the verifier validates the authored graph.
    let mut graph = bloq_graph::lower_blog_ast_lenient(
        &bloq_graph::parse_blog_to_ast(&source.blog)?,
        source.inputs,
    )?;
    for name in source.false_arms {
        graph.set_shown_branch_arm(&name, false)?;
    }
    Ok(graph)
}

/// Distance to a finite wire segment, including a zero-length segment.
pub fn distance_to_segment(point: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len2 = ab.dot(ab);
    if len2 <= f32::EPSILON {
        return point.distance(a);
    }
    let ap = point - a;
    let t = (ap.dot(ab) / len2).clamp(0.0, 1.0);
    point.distance(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplified_long_edge_bends_around_unrelated_spider() {
        let positions = [
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(60.0, 0.0)),
            (2, Vec2::new(120.0, 0.0)),
        ]
        .into();
        let curve = route_simplified_edge(0, 2, &positions, &[]);
        assert_eq!(curve[0], positions[&0]);
        assert_eq!(curve[2], positions[&2]);
        for step in 0..100 {
            let clearance = distance_to_segment(
                positions[&1],
                quadratic_point(curve, step as f32 / 100.0),
                quadratic_point(curve, (step + 1) as f32 / 100.0),
            );
            assert!(clearance >= 20.0, "edge passes through unrelated spider");
        }
    }

    #[test]
    fn simplified_routes_separate_collinear_wires_and_hadamard_boxes() {
        let positions: std::collections::HashMap<usize, Vec2> = [
            (0, Vec2::new(0.0, 0.0)),
            (1, Vec2::new(300.0, 0.0)),
            (2, Vec2::new(100.0, 0.0)),
            (3, Vec2::new(200.0, 0.0)),
        ]
        .into();
        let existing =
            super::sample_simplified_edge([positions[&0], Vec2::new(150.0, 0.0), positions[&1]]);
        let curve = route_simplified_edge(2, 3, &positions, &[existing]);
        assert_ne!(
            curve[1].y, 0.0,
            "nested collinear wires must not hide each other"
        );

        let edge = super::SimplifiedEdge {
            vertices: [2, 3],
            points: curve,
            hadamard: true,
            marker: quadratic_point(curve, 0.5),
        };
        let marker = super::simplified_hadamard_position(
            curve,
            &positions,
            std::slice::from_ref(&edge),
            &[],
        );
        assert!(
            marker.distance(edge.marker) >= 12.0,
            "Hadamard boxes must remain distinct"
        );
        assert!(
            positions
                .values()
                .all(|&position| marker.distance(position) >= 25.0)
        );
    }
}
