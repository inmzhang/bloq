//! Piecewise-linear spacetime volumes of the three in-place rotations.
//! A section tracks both physical edges and the two moving logical corners.

use bloq_graph::{Basis, GradualRotation, PatchRotationKind, Pauli};
use bloq_utils::RGBA;
use glam::{Vec3, vec3};

use super::surfaces::correlation_surface_color;
use super::{FaceStyle, GltfData};

#[derive(Clone, Copy)]
struct Section {
    z: f32,
    low: f32,
    high: f32,
    left: f32,
    right: f32,
}

pub(super) struct Geometry {
    right: Vec3,
    up: Vec3,
    side: Basis,
    start: Section,
    exchange: Section,
    end: Section,
}

impl Geometry {
    pub(super) fn new(kind: PatchRotationKind, stride: f32) -> Self {
        let rotation = kind
            .gradual_rotation()
            .expect("gradual geometry requires a gradual rotation");
        let ([right, up], side) = kind
            .gradual_frame()
            .expect("gradual geometry requires a validated gradual frame");
        let [right, up] = [right, up].map(|axis| axis.as_vec2().extend(0.0));
        let start = Section {
            z: -0.5,
            low: -0.5,
            high: 0.5,
            left: -0.5,
            right: 0.5,
        };
        let mut end = Section {
            z: 0.5,
            left: 0.5,
            right: -0.5,
            ..start
        };
        let exchange = match rotation {
            GradualRotation::Sequential(_) => {
                end.z += stride;
                Section {
                    z: stride * 0.5,
                    low: -0.5 - stride,
                    right: -0.5,
                    ..start
                }
            }
            GradualRotation::Balanced(_) => {
                // Stop just short of the center of the flanking cell. Even
                // at zero pipe length the other half has a visible clearance.
                let reach = stride - 0.05;
                Section {
                    z: 0.0,
                    low: -reach,
                    high: reach,
                    left: 0.0,
                    right: 0.0,
                }
            }
            GradualRotation::Extended(_) => Section {
                low: -0.5 - stride,
                high: 0.5 + stride,
                ..end
            },
        };
        Self {
            right,
            up,
            side,
            start,
            exchange,
            end,
        }
    }

    pub(super) fn mesh(&self) -> GltfData {
        let mut data = GltfData::default();
        let a = self.start;
        let b = self.exchange;
        let c = self.end;
        self.cap(&mut data, a.low, a.high, a.z, true);
        self.slab(&mut data, a, b, self.side.flip());
        if b.z == c.z {
            // Extended measures both wings in the output time plane.
            self.cap(&mut data, b.low, c.low, c.z, false);
            self.cap(&mut data, c.high, b.high, c.z, false);
        } else {
            self.slab(&mut data, b, c, self.side);
        }
        self.cap(&mut data, c.low, c.high, c.z, false);
        data
    }

    fn cap(&self, data: &mut GltfData, low: f32, high: f32, z: f32, input: bool) {
        let basis = if input { self.side.flip() } else { self.side };
        self.panel(
            data,
            [
                vec3(-0.5, low, z),
                vec3(0.5, low, z),
                vec3(0.5, high, z),
                vec3(-0.5, high, z),
            ],
            basis,
            input,
        );
    }

    fn slab(&self, data: &mut GltfData, a: Section, b: Section, edge: Basis) {
        for (lo, hi, reverse) in [(a.low, b.low, false), (a.high, b.high, true)] {
            self.panel(
                data,
                [
                    vec3(-0.5, lo, a.z),
                    vec3(0.5, lo, a.z),
                    vec3(0.5, hi, b.z),
                    vec3(-0.5, hi, b.z),
                ],
                edge,
                reverse,
            );
        }
        // On the left the original side basis lies above corner 4. On
        // the right it lies below corner 2, all the way through the swap.
        for (x, ca, cb, lower, reverse) in [
            (-0.5, a.left, b.left, self.side.flip(), true),
            (0.5, a.right, b.right, self.side, false),
        ] {
            let mut side = |u, v, w, t, basis| {
                self.panel(
                    data,
                    [
                        vec3(x, u, a.z),
                        vec3(x, v, a.z),
                        vec3(x, w, b.z),
                        vec3(x, t, b.z),
                    ],
                    basis,
                    reverse,
                )
            };
            side(a.low, ca, cb, b.low, lower);
            side(ca, a.high, b.high, cb, lower.flip());
        }
    }

    fn panel(&self, data: &mut GltfData, points: [Vec3; 4], basis: Basis, reverse: bool) {
        let mut points = points.map(|p| p.x * self.right + p.y * self.up + p.z * Vec3::Z);
        if reverse ^ (self.right.cross(self.up).z < 0.0) {
            points.reverse();
        }
        // When a logical corner meets an edge one end of the panel
        // collapses to a point. Emit only its non-degenerate triangle.
        let [a, b, c, d] = points;
        data.add_triangles(
            basis.into(),
            [[a, b, c], [c, d, a]]
                .into_iter()
                .filter(|[u, v, w]| u != v && v != w && u != w),
        );
        data.add_line(
            RGBA::LINE_BLACK,
            [[a, b], [b, c], [c, d], [d, a]]
                .into_iter()
                .filter(|[u, v]| u != v),
        );
    }

    /// Each diagonal stays inside the original square for the entire
    /// rotation. The triangular check products on the two caps join it to
    /// the middle lines of the adjacent pipes, just as in the compiler.
    pub(super) fn add_surface(&self, origin: Vec3, pauli: Pauli, data: &mut GltfData) {
        let horizontal = Pauli::from(self.side) == pauli;
        let x = self.right * 0.5;
        let y = self.up * 0.5;
        let (input, output, diagonal) = if horizontal {
            (x, -y, x - y)
        } else {
            (y, x, x + y)
        };
        let a = origin + Vec3::Z * self.start.z;
        let b = origin + Vec3::Z * self.end.z;
        let color = correlation_surface_color(pauli);
        data.add_prism_face(
            [a - diagonal, a + diagonal, b + diagonal, b - diagonal],
            color,
            FaceStyle::Fill,
        );
        for sign in [-1.0, 1.0] {
            let mut input_tri = [a, a + sign * input, a + sign * diagonal];
            let mut output_tri = [b, b + sign * diagonal, b + sign * output];
            if sign < 0.0 {
                input_tri.swap(1, 2);
                output_tri.swap(1, 2);
            }
            data.add_triangles(color, [input_tri, output_tri]);
        }
    }
}
