//! Inverse Clifford tableau. Row 2j represents R† X_j R, row 2j+1 R† Z_j R.
//! A row stores the exponent of i separately from two packed halves (X, Z).
//! For sparse tableaux we index X by column. A measurement then finds exactly
//! the rows it changes without taking a symplectic dot product per row.

mod transpose;

use transpose::Transpose;

use crate::pauli::{Axis, bit, contains, ones, product_phase, support, xor_product};
use crate::{Gate1Q, PauliBasis, PauliString};

/// Specialize common word counts without imposing a maximum physical width.
/// W = 0 selects the slice-length implementation.
macro_rules! by_width {
    ($words:expr, $w:ident, $expr:expr) => {
        match $words {
            1 => {
                const $w: usize = 1;
                $expr
            }
            2 => {
                const $w: usize = 2;
                $expr
            }
            4 => {
                const $w: usize = 4;
                $expr
            }
            8 => {
                const $w: usize = 8;
                $expr
            }
            16 => {
                const $w: usize = 16;
                $expr
            }
            _ => {
                const $w: usize = 0;
                $expr
            }
        }
    };
}
pub(crate) use by_width;

#[derive(Clone, Debug)]
pub(crate) struct Frame {
    pub(crate) words: usize,
    rows: Vec<u64>,
    phase: Vec<u8>,
    transpose: Transpose,
}

#[inline]
fn halves(words: &[u64], width: usize, row: usize) -> (&[u64], &[u64]) {
    words[2 * width * row..][..2 * width].split_at(width)
}

#[inline]
fn halves_mut(words: &mut [u64], width: usize, row: usize) -> (&mut [u64], &mut [u64]) {
    words[2 * width * row..][..2 * width].split_at_mut(width)
}

#[inline(always)]
fn two_mut<T>(values: &mut [T], stride: usize, a: usize, b: usize) -> (&mut [T], &mut [T]) {
    debug_assert_ne!(a, b);
    if a < b {
        let (left, right) = values.split_at_mut(stride * b);
        (&mut left[stride * a..][..stride], &mut right[..stride])
    } else {
        let (left, right) = values.split_at_mut(stride * a);
        (&mut right[..stride], &mut left[stride * b..][..stride])
    }
}

impl Frame {
    pub(crate) fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        let mut frame = Self {
            words,
            rows: vec![0; 4 * n * words],
            phase: vec![0; 2 * n],
            transpose: Transpose::new(2 * n * words),
        };
        for q in 0..n {
            frame.rows[4 * q * words + q / 64] = bit(q);
            frame.rows[(4 * q + 3) * words + q / 64] = bit(q);
        }
        frame
    }

    pub(crate) fn num_qubits(&self) -> usize {
        self.phase.len() / 2
    }

    pub(crate) fn grown(&self, n: usize) -> Self {
        let mut next = Self::new(n);
        let w = next.words;
        next.phase[..self.phase.len()].copy_from_slice(&self.phase);
        for r in 0..self.phase.len() {
            let (x, z) = halves(&self.rows, self.words, r);
            let (new_x, new_z) = halves_mut(&mut next.rows, w, r);
            new_x[..self.words].copy_from_slice(x);
            new_z[..self.words].copy_from_slice(z);
        }
        next
    }

    #[inline]
    fn width<const W: usize>(&self) -> usize {
        if W == 0 { self.words } else { W }
    }

    /// Multiply a row by another, including the Z/X crossing phase.
    #[inline]
    fn multiply<const W: usize>(&mut self, dst: usize, src: usize, delta: u8) {
        let w = self.width::<W>();
        let (a, b) = two_mut(&mut self.rows, 2 * w, dst, src);
        let (x, z) = a.split_at_mut(w);
        let (u, v) = b.split_at(w);
        let sign = product_phase(x, z, u, v);
        self.transpose.on_row_xor(dst, u);
        self.phase[dst] = (self.phase[dst] + self.phase[src] + delta + sign) & 3;
    }

    /// CX and CZ both multiply one row from each site by the unchanged
    /// row of the other. Split the two sites only once, then stream both
    /// products before doing any work on the optional transpose.
    #[inline]
    fn entangle<const W: usize>(&mut self, a: usize, b: usize, cx: bool) {
        let w = self.width::<W>();
        let (left, right) = two_mut(&mut self.rows, 4 * w, a, b);
        let (dst_a, src_a) = left.split_at_mut(2 * w);
        let (x_row, z_row) = right.split_at_mut(2 * w);
        let (dst_b, src_b) = if cx { (z_row, x_row) } else { (x_row, z_row) };
        let (x, z) = dst_a.split_at_mut(w);
        let (bx, bz) = src_b.split_at(w);
        let sign_a = product_phase(x, z, bx, bz);
        let (x, z) = dst_b.split_at_mut(w);
        let (ax, az) = src_a.split_at(w);
        let sign_b = product_phase(x, z, ax, az);
        let i = 2 * a;
        let j = 2 * b + usize::from(cx);
        self.phase[i] = (self.phase[i] + self.phase[j ^ 1] + sign_a) & 3;
        self.phase[j] = (self.phase[j] + self.phase[i ^ 1] + sign_b) & 3;
        self.transpose.on_row_xor(i, bx);
        self.transpose.on_row_xor(j, ax);
    }

    #[inline]
    fn swap_rows<const W: usize>(&mut self, a: usize, b: usize) {
        let w = self.width::<W>();
        let (first, second) = two_mut(&mut self.rows, 2 * w, a, b);
        self.transpose.on_row_swap(a, b, &first[..w], &second[..w]);
        first.swap_with_slice(second);
        self.phase.swap(a, b);
    }

    pub(crate) fn swap(&mut self, a: usize, b: usize) {
        if a != b {
            self.swap_rows::<0>(2 * a, 2 * b);
            self.swap_rows::<0>(2 * a + 1, 2 * b + 1);
        }
    }

    pub(crate) fn pauli(&mut self, p: Axis<'_>) {
        p.rows(|r| self.phase[r ^ 1] ^= 2);
    }

    /// Substitute G† X G and G† Z G in the two rows. Only an image
    /// containing Y requires a row product. Its phase depends on XZ vs ZX.
    #[inline(always)]
    pub(crate) fn gate1<const W: usize>(&mut self, gate: Gate1Q, q: usize) {
        use PauliBasis::*;
        let ((x, sx), (z, sz)) = gate.inverse().images();
        let r = 2 * q;
        let swap = x == Z || z == X;
        if swap {
            self.swap_rows::<W>(r, r + 1);
        }
        if x == Y {
            self.multiply::<W>(r, r + 1, if swap { 3 } else { 1 });
        }
        if z == Y {
            self.multiply::<W>(r + 1, r, if swap { 1 } else { 3 });
        }
        self.phase[r] ^= 2 * u8::from(sx);
        self.phase[r + 1] ^= 2 * u8::from(sz);
    }

    #[inline(always)]
    pub(crate) fn gate2<const W: usize>(
        &mut self,
        control: PauliBasis,
        target: PauliBasis,
        a: usize,
        b: usize,
    ) {
        use PauliBasis::*;
        if matches!((control, target), (Z, X) | (X, Z)) {
            let (c, t) = if control == Z { (a, b) } else { (b, a) };
            self.entangle::<W>(c, t, true);
        } else {
            let change = |axis| match axis {
                X => Some(Gate1Q::H),
                Y => Some(Gate1Q::SqrtX),
                Z => None,
            };
            if let Some(g) = change(control) {
                self.gate1::<W>(g, a);
            }
            if let Some(g) = change(target) {
                self.gate1::<W>(g, b);
            }
            self.entangle::<W>(a, b, false);
            if let Some(g) = change(control) {
                self.gate1::<W>(g.inverse(), a);
            }
            if let Some(g) = change(target) {
                self.gate1::<W>(g.inverse(), b);
            }
        }
    }

    /// Compute i^phase X^x Z^z = R† P R into caller-owned words.
    #[inline]
    pub(crate) fn preimage(&self, p: Axis<'_>, x: &mut [u64], z: &mut [u64]) -> u8 {
        by_width!(self.words, W, self.preimage_words::<W>(p, x, z))
    }

    fn preimage_words<const W: usize>(&self, p: Axis<'_>, x: &mut [u64], z: &mut [u64]) -> u8 {
        let w = self.width::<W>();
        let x = &mut x[..w];
        let z = &mut z[..w];
        if let Axis::Basis(b, q) = p
            && b != PauliBasis::Y
        {
            let r = 2 * q + usize::from(b == PauliBasis::Z);
            let (a, b) = halves(&self.rows, w, r);
            x.copy_from_slice(a);
            z.copy_from_slice(b);
            return self.phase[r];
        }
        let mut first = true;
        let mut phase = p.phase();
        let mut crossings = 0;
        p.rows(|r| {
            let (a, b) = halves(&self.rows, w, r);
            phase = phase.wrapping_add(self.phase[r]);
            if first {
                x.copy_from_slice(a);
                z.copy_from_slice(b);
                first = false;
                return;
            }
            crossings ^= xor_product(x, z, a, b);
        });
        if first {
            x.fill(0);
            z.fill(0);
        }
        (phase ^ ((crossings.count_ones() as u8 & 1) << 1)) & 3
    }

    /// Stream a Clifford expectation one word at a time without scratch
    /// storage. Any nonzero X word makes the expectation zero.
    pub(crate) fn stabilizer_expectation(&self, p: Axis<'_>) -> f64 {
        let mut phase = p.phase();
        let mut crossings = 0;
        for i in 0..self.words {
            let (mut x, mut z) = (0, 0);
            p.rows(|r| {
                if i == 0 {
                    phase = phase.wrapping_add(self.phase[r]);
                }
                let (a, b) = halves(&self.rows, self.words, r);
                crossings ^= z & a[i];
                x ^= a[i];
                z ^= b[i];
            });
            if x != 0 {
                return 0.;
            }
        }
        phase ^= 2 * (crossings.count_ones() as u8 & 1);
        if phase & 2 == 0 { 1. } else { -1. }
    }

    #[inline]
    pub(crate) fn decompose(&self, p: Axis<'_>, out: &mut PauliString) {
        if out.num_qubits() != self.num_qubits() {
            *out = PauliString::new(self.num_qubits());
        }
        out.phase = self.preimage(p, &mut out.x, &mut out.z);
    }

    pub(crate) fn controlled(
        &mut self,
        a: &PauliString,
        b: &PauliString,
        qa: &PauliString,
        qb: &PauliString,
    ) {
        // Conjugating a row which anticommutes with both axes contributes
        // an extra minus sign, including when the two products overlap.
        Axis::Product(a).rows(|r| self.append(r ^ 1, qb));
        Axis::Product(b).rows(|r| {
            self.append(r ^ 1, qa);
            let q = r / 2;
            if q < a.num_qubits() && if r % 2 == 0 { a.xbit(q) } else { a.zbit(q) } {
                self.phase[r ^ 1] ^= 2;
            }
        });
    }

    /// For an odd quarter turn only rows anticommuting with the physical
    /// axis change. Even turns reduce to a Pauli or a global phase.
    pub(crate) fn quarter_turn(&mut self, p: Axis<'_>, preimage: &PauliString, turns: u8) {
        match turns & 3 {
            0 => {}
            2 => self.pauli(p),
            odd => p.rows(|r| {
                self.append(r ^ 1, preimage);
                self.phase[r ^ 1] = (self.phase[r ^ 1] + 4 - odd) & 3;
            }),
        }
    }

    fn append(&mut self, r: usize, p: &PauliString) {
        let w = self.words;
        let (x, z) = halves_mut(&mut self.rows, w, r);
        let sign = product_phase(x, z, &p.x, &p.z);
        self.transpose.on_row_xor(r, &p.x);
        self.phase[r] = (self.phase[r] + p.phase + sign) & 3;
    }

    /// For Q = R† P R with X at pivot p, append V = (I + s Q Z_p) / √2.
    /// V takes the zero slice to the measured eigenspace. A row t changes
    /// to s t Q Z_p precisely when [t,Q] xor [t,Z_p] is odd. The first
    /// bit is known in physical coordinates, the second is column p.
    pub(crate) fn project_x(
        &mut self,
        p: Axis<'_>,
        preimage: &PauliString,
        pivot: usize,
        outcome: bool,
    ) {
        by_width!(
            self.words,
            W,
            self.project_x_words::<W>(p, preimage, pivot, outcome)
        )
    }

    fn project_x_words<const W: usize>(
        &mut self,
        p: Axis<'_>,
        preimage: &PauliString,
        pivot: usize,
        outcome: bool,
    ) {
        let w = self.width::<W>();
        let stride = 2 * w;
        let phase = preimage.phase ^ (2 * u8::from(outcome));
        let (a, b) = (&preimage.x[..w], &preimage.z[..w]);
        let columns = self.transpose.project(&self.rows, w);
        if columns.is_empty() {
            // Use the spare phase bit as a temporary physical support mask.
            p.rows(|r| self.phase[r ^ 1] |= 4);
            for (row, sign) in self.rows.chunks_exact_mut(stride).zip(&mut self.phase) {
                let (x, z) = row.split_at_mut(w);
                if contains(x, pivot) != (*sign & 4 != 0) {
                    *sign += phase + product_phase(x, z, a, b);
                    z[pivot / 64] ^= bit(pivot);
                }
                *sign &= 3;
            }
            return;
        }
        let column = pivot * stride;
        // Temporarily store the affected set in the pivot column. Its
        // final value is just the physical anticommutation mask of P.
        p.rows(|r| columns[column + r / 64] ^= bit(r ^ 1));
        for i in 0..stride {
            let affected = std::mem::take(&mut columns[column + i]);
            if affected == 0 {
                continue;
            }
            for offset in ones(affected) {
                let r = i * 64 + offset;
                let (x, z) = halves_mut(&mut self.rows, w, r);
                self.phase[r] = (self.phase[r] + phase + product_phase(x, z, a, b)) & 3;
                z[pivot / 64] ^= bit(pivot);
            }
            for j in support(a) {
                if j != pivot {
                    columns[j * stride + i] ^= affected;
                }
            }
        }
        p.rows(|r| columns[column + r / 64] ^= bit(r ^ 1));
    }

    pub(crate) fn light_pivot(&self, x: &[u64], active: &[u64], first: usize) -> usize {
        self.transpose.light_pivot(x, active, first)
    }

    /// Append the Clifford |0><0| ⊗ I + |1><1| ⊗ P. The pivot has
    /// already been removed from P. No existing amplitudes are involved.
    pub(crate) fn controlled_from(
        &mut self,
        physical: Axis<'_>,
        pivot: usize,
        y: bool,
        rest: &PauliString,
    ) {
        if let Some(columns) = self.transpose.begin_control(&self.rows, self.words) {
            Self::indexed_control(
                &mut self.rows,
                &mut self.phase,
                columns,
                physical,
                pivot,
                y,
                rest,
            );
            return;
        }
        // Q = (X_p or Y_p) P. For a row t the sign [t,P] is
        // [physical row, physical axis] xor z_p xor (y & x_p).
        // This avoids a whole symplectic dot product per row.
        physical.rows(|r| self.phase[r ^ 1] |= 4);
        let w = self.words;
        for (r, (row, phase)) in self
            .rows
            .chunks_exact_mut(2 * w)
            .zip(&mut self.phase)
            .enumerate()
        {
            let (x, z) = row.split_at_mut(w);
            let take = contains(x, pivot);
            let anti = (*phase & 4 != 0) ^ contains(z, pivot) ^ (y & take);
            *phase &= 3;
            if anti {
                z[pivot / 64] ^= bit(pivot);
            }
            if take {
                let sign = product_phase(x, z, &rest.x, &rest.z);
                *phase = (*phase + rest.phase + sign + 2 * u8::from(anti)) & 3;
                self.transpose.control_xor(r, &rest.x);
            }
        }
    }

    /// Find the pivot X and Z bits of all rows in parallel. The Z
    /// column changes to M xor (y & X), for M the physical commutator.
    /// All non-pivot column changes are copies of the original X column.
    fn indexed_control(
        rows: &mut [u64],
        phase: &mut [u8],
        (columns, z_columns): (&mut [u64], &mut [u64]),
        physical: Axis<'_>,
        pivot: usize,
        y: bool,
        rest: &PauliString,
    ) {
        let w = rest.x.len();
        let stride = 2 * w;
        let base = pivot * stride;
        physical.rows(|r| z_columns[base + r / 64] ^= bit(r ^ 1));
        for i in 0..stride {
            let take = columns[base + i];
            let anti = z_columns[base + i] ^ if y { take } else { 0 };
            z_columns[base + i] = if y { take } else { 0 };
            for j in ones(anti) {
                let r = 64 * i + j;
                rows[r * stride + w + pivot / 64] ^= bit(pivot);
            }
            if take == 0 {
                continue;
            }
            for j in ones(take) {
                let r = 64 * i + j;
                let (x, z) = halves_mut(rows, w, r);
                let sign = product_phase(x, z, &rest.x, &rest.z);
                phase[r] = (phase[r] + rest.phase + sign + 2 * u8::from(anti & bit(j) != 0)) & 3;
            }
            for j in support(&rest.x) {
                columns[j * stride + i] ^= take;
            }
            for j in support(&rest.z) {
                z_columns[j * stride + i] ^= take;
            }
        }
        physical.rows(|r| z_columns[base + r / 64] ^= bit(r ^ 1));
    }

    /// Append CNOTs from the other masked positions into the pivot, then
    /// (in the new coordinates) fix its input to the requested offset.
    pub(crate) fn fan_in(&mut self, pivot: usize, mask: &[u64], offset: bool) {
        let w = self.words;
        let column = self.transpose.column_mut(pivot, 2 * w);
        if mask.iter().all(|&word| word == 0) {
            self.absorb(pivot, PauliBasis::Z, offset);
            return;
        }
        for r in 0..self.phase.len() {
            let (x, z) = halves_mut(&mut self.rows, w, r);
            let mut parity = 0;
            for i in 0..w {
                parity ^= x[i] & mask[i];
            }
            if parity.count_ones() & 1 != 0 {
                x[pivot / 64] ^= bit(pivot);
                if let Some(word) = column.get_mut(r / 64) {
                    *word ^= bit(r);
                }
            }
            if contains(z, pivot) {
                if offset {
                    self.phase[r] ^= 2;
                }
                for i in 0..w {
                    z[i] ^= mask[i];
                }
            }
        }
    }

    /// Absorb a product eigenvector into R as |0>, |1>, ±X or ±Y.
    pub(crate) fn absorb(&mut self, p: usize, basis: PauliBasis, negative: bool) {
        if basis == PauliBasis::Z {
            let w = self.words;
            if negative {
                for r in 0..self.phase.len() {
                    if self.rows[(2 * r + 1) * w + p / 64] & bit(p) != 0 {
                        self.phase[r] ^= 2;
                    }
                }
            }
            return;
        }
        self.absorb_graph(p, basis, negative, &[]);
    }

    /// Fuse a layer of incident CZ edges with the local eigenstate.
    /// In V = CZ_edges S^y Z^negative H, H cancels the CZ crossing
    /// phase, so the parity of the neighbours only affects the new X.
    #[inline]
    pub(crate) fn absorb_graph(
        &mut self,
        p: usize,
        basis: PauliBasis,
        negative: bool,
        edges: &[u64],
    ) {
        let w = self.words;
        let column = self.transpose.column_mut(p, 2 * w);
        let y = basis == PauliBasis::Y;
        for (r, row) in self.rows.chunks_exact_mut(2 * w).enumerate() {
            let (x, z) = row.split_at_mut(w);
            let has_x = contains(x, p);
            let has_z = contains(z, p);
            let mut parity = 0;
            for (&bits, &mask) in x.iter().zip(edges) {
                parity ^= bits & mask;
            }
            if has_x {
                self.phase[r] = (self.phase[r] + u8::from(y) + 2 * u8::from(negative ^ has_z)) & 3;
                for (bits, &mask) in z.iter_mut().zip(edges) {
                    *bits ^= mask;
                }
            }
            if has_x != (has_z ^ (has_x && y) ^ (parity.count_ones() & 1 != 0)) {
                x[p / 64] ^= bit(p);
                if let Some(word) = column.get_mut(r / 64) {
                    *word ^= bit(r);
                }
            }
            if has_z != has_x {
                z[p / 64] ^= bit(p);
            }
        }
    }
}
