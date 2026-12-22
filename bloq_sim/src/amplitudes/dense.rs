use super::{Complex, Local};

/// Split real and imaginary arrays keep the hot butterfly inputs contiguous.
#[derive(Clone, Debug)]
pub(crate) enum Dense {
    // A freshly injected magic state requires no separate array allocations.
    Pair([f64; 2], [f64; 2]),
    // Two contiguous, equal-length streams in one allocation.
    Vector(Vec<f64>),
}

#[inline]
fn signed(value: f64, key: usize, mask: usize) -> f64 {
    f64::from_bits(value.to_bits() ^ (((key & mask).count_ones() as u64) << 63))
}

// The token obtained from Cpu::get proves that the selected kernel can
// run on this processor. Keep dispatch out of small vectors and out of
// the tableau. Inline the same safe loops into each feature context.
macro_rules! run_dense {
    ($len:expr, $op:expr $(, $ret:ty)?) => {{
        #[cfg(all(
            feature = "runtime-simd",
            target_arch = "x86_64",
            not(target_feature = "avx512vpopcntdq")
        ))]
        if $len >= 64 {
            use cpu_dispatch::{Cpu, kernel};

            kernel! {
                "avx512f", "avx512bw", "avx512vl", "avx512dq",
                "avx512vpopcntdq", "popcnt", "bmi1", "bmi2" =>
                fn avx512(op: impl FnOnce() $(-> $ret)?) $(-> $ret)? { op() }
            }
            kernel! {
                "avx2", "fma", "popcnt", "bmi1", "bmi2" =>
                fn avx2(op: impl FnOnce() $(-> $ret)?) $(-> $ret)? { op() }
            }
            if let Some(cpu) = Cpu::get() {
                return avx512(cpu, || $op);
            }
            if let Some(cpu) = Cpu::get() {
                return avx2(cpu, || $op);
            }
        }
        $op
    }};
}

impl Dense {
    pub(super) fn new(n: usize) -> Self {
        if n == 2 {
            Self::Pair([0.; 2], [0.; 2])
        } else {
            Self::Vector(vec![0.; 2 * n])
        }
    }

    #[inline]
    pub(super) fn parts(&self) -> (&[f64], &[f64]) {
        match self {
            Self::Pair(re, im) => (re, im),
            Self::Vector(data) => data.split_at(data.len() / 2),
        }
    }

    #[inline]
    fn parts_mut(&mut self) -> (&mut [f64], &mut [f64]) {
        match self {
            Self::Pair(re, im) => (re, im),
            Self::Vector(data) => {
                let n = data.len() / 2;
                data.split_at_mut(n)
            }
        }
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.parts().0.len()
    }

    #[inline]
    pub(super) fn get(&self, i: usize) -> Complex {
        let (re, im) = self.parts();
        Complex {
            re: re[i],
            im: im[i],
        }
    }

    #[inline]
    pub(super) fn set(&mut self, i: usize, v: Complex) {
        let (re, im) = self.parts_mut();
        re[i] = v.re;
        im[i] = v.im;
    }

    pub(super) fn normalize(&mut self) {
        run_dense!(self.len(), self.kernel_normalize())
    }

    #[inline(always)]
    fn kernel_normalize(&mut self) {
        let (re, im) = self.parts();
        // Fixed lanes vectorize the sum. Only lengths 1 and 2 have a tail.
        let mut sums = [0.; 4];
        let (real, tail_re) = re.as_chunks::<4>();
        let (imag, tail_im) = im.as_chunks::<4>();
        for (r, i) in real.iter().zip(imag) {
            for lane in 0..4 {
                sums[lane] += r[lane] * r[lane] + i[lane] * i[lane];
            }
        }
        let tail: f64 = tail_re
            .iter()
            .zip(tail_im)
            .map(|(r, i)| r * r + i * i)
            .sum();
        self.scale_to_unit(tail + sums.into_iter().sum::<f64>());
    }

    #[inline(always)]
    fn scale_to_unit(&mut self, sum: f64) {
        if sum > 0. {
            let factor = 1. / sum.sqrt();
            let (re, im) = self.parts_mut();
            for (r, i) in re.iter_mut().zip(im) {
                *r *= factor;
                *i *= factor;
            }
        }
    }

    /// Each pair of output slices is a complex scalar times the same
    /// contiguous low-bit vector. Include zeros to keep the streams linear.
    pub(super) fn tensor(&mut self, low: &Self, high: &Self) {
        run_dense!(self.len(), self.kernel_tensor(low, high))
    }

    #[inline(always)]
    fn kernel_tensor(&mut self, low: &Self, high: &Self) {
        let (re, im) = self.parts_mut();
        let (lo_re, lo_im) = low.parts();
        let (hi_re, hi_im) = high.parts();
        let width = lo_re.len();
        for ((r, i), (&a, &b)) in re
            .chunks_exact_mut(width)
            .zip(im.chunks_exact_mut(width))
            .zip(hi_re.iter().zip(hi_im))
        {
            for ((r, i), (&x, &y)) in r.iter_mut().zip(i).zip(lo_re.iter().zip(lo_im)) {
                *r = a * x - b * y;
                *i = a * y + b * x;
            }
        }
    }

    pub(super) fn prune(&mut self, eps2: f64) -> usize {
        run_dense!(self.len(), self.kernel_prune(eps2), usize)
    }

    #[inline(always)]
    fn kernel_prune(&mut self, eps2: f64) -> usize {
        let (re, im) = self.parts_mut();
        let mut count = 0;
        // The common full-support case only needs a read-only reduction.
        for (&a, &b) in re.iter().zip(im.iter()) {
            count += usize::from(a * a + b * b > eps2);
        }
        if count == re.len() {
            return count;
        }
        let mut sum = 0.;
        let mut dropped = false;
        for (a, b) in re.iter_mut().zip(im) {
            let weight = *a * *a + *b * *b;
            if weight <= eps2 {
                dropped |= weight != 0.;
                *a = 0.;
                *b = 0.;
            } else {
                sum += weight;
            }
        }
        if dropped {
            self.scale_to_unit(sum);
        }
        count
    }

    pub(super) fn expectation(&self, p: Local) -> f64 {
        run_dense!(self.len(), self.kernel_expectation(p), f64)
    }

    #[inline(always)]
    fn kernel_expectation(&self, p: Local) -> f64 {
        let (re, im) = self.parts();
        let x = p.x as usize;
        let z = p.z as usize;
        let mut sums = [0.; 4];
        if x == 0 {
            for (i, (&r, &s)) in re.iter().zip(im.iter()).enumerate() {
                sums[i % 4] += signed(r * r + s * s, i, z);
            }
        } else {
            // Evaluate each conjugate pair once.
            let stride = 1usize << x.ilog2();
            for offset in (0..re.len()).step_by(2 * stride) {
                for i in offset..offset + stride {
                    let j = i ^ x;
                    let dot = if p.phase & 1 == 0 {
                        re[i] * re[j] + im[i] * im[j]
                    } else {
                        re[i] * im[j] - im[i] * re[j]
                    };
                    sums[i % 4] += signed(dot, i, z);
                }
            }
        }
        let result = sums.into_iter().sum::<f64>() * if x == 0 { 1. } else { 2. };
        if p.phase & 2 != 0 { -result } else { result }
    }

    pub(super) fn rotate(&mut self, p: Local, c: f64, s: f64) {
        run_dense!(self.len(), self.kernel_rotate(p, c, s))
    }

    #[inline(always)]
    fn kernel_rotate(&mut self, p: Local, c: f64, s: f64) {
        let (re, im) = self.parts_mut();
        let s = if p.phase & 2 == 0 { s } else { -s };
        let x = p.x as usize;
        let z = p.z as usize;
        if x == 0 {
            for (i, (r, t)) in re.iter_mut().zip(im).enumerate() {
                let u = signed(s, i, z);
                (*r, *t) = (c * *r + u * *t, c * *t - u * *r);
            }
            return;
        }
        // The highest flip bit partitions the array into disjoint low/high
        // chunks. With one flip the inner streams have unit stride.
        let width = 1usize << x.ilog2();
        for (block, (real, imag)) in re
            .chunks_exact_mut(2 * width)
            .zip(im.chunks_exact_mut(2 * width))
            .enumerate()
        {
            let (r0, r1) = real.split_at_mut(width);
            let (i0, i1) = imag.split_at_mut(width);
            let weights = (c, signed(s, block * 2 * width, z));
            let permute = x ^ width;
            match (permute == 0, p.phase & 1 == 0) {
                (true, true) => butterfly::<true, true>(r0, r1, i0, i1, weights, z, permute),
                (true, false) => butterfly::<true, false>(r0, r1, i0, i1, weights, z, permute),
                (false, true) => butterfly::<false, true>(r0, r1, i0, i1, weights, z, permute),
                (false, false) => butterfly::<false, false>(r0, r1, i0, i1, weights, z, permute),
            }
        }
    }

    /// CCZ = I − 2 Π, where Π projects onto three simultaneous −1
    /// eigenvalues. Row-reduce the flips of the three *negated* Paulis.
    /// Diagonal constraints decide which orbits contribute. Each remaining
    /// orbit carries a rank-one projector of size at most eight.
    pub(super) fn ccz(&mut self, axes: [Local; 3]) {
        run_dense!(self.len(), self.kernel_ccz(axes))
    }

    #[inline(always)]
    fn kernel_ccz(&mut self, axes: [Local; 3]) {
        let mut pivots = 0;
        let mut translations = [Local::default(); 8];
        let mut size = 1;
        let mut constraints = [Local::default(); 3];
        let mut count = 0;
        for mut g in axes {
            g.phase ^= 2;
            // Products already generated give a unique representative for
            // each assignment on the current pivots.
            let cancel = translations[..size]
                .iter()
                .find(|h| (g.x ^ h.x) & pivots == 0)
                .copied()
                .expect("independent flip pivots");
            g = g.times(cancel);
            if g.x == 0 {
                constraints[count] = g;
                count += 1;
            } else {
                pivots |= g.x & g.x.wrapping_neg();
                for j in 0..size {
                    translations[j + size] = translations[j].times(g);
                }
                size *= 2;
            }
        }
        let constraints = &constraints[..count];
        match size {
            1 => self.reflect::<1>(pivots, &translations, constraints),
            2 => self.reflect::<2>(pivots, &translations, constraints),
            4 => self.reflect::<4>(pivots, &translations, constraints),
            8 => self.reflect::<8>(pivots, &translations, constraints),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    fn reflect<const N: usize>(&mut self, pivots: u64, group: &[Local; 8], constraints: &[Local]) {
        let (re, im) = self.parts_mut();
        let mut next = 0;
        while next < re.len() as u64 {
            // Advance the non-pivot counter, carrying across all pivot bits.
            let i = next;
            next = (i + pivots + 1) & !pivots;
            if constraints.iter().any(|g| g.at(i) != 0) {
                continue;
            }
            let mut sum = Complex::ZERO;
            let mut phases = [0; N];
            for (g, phase) in group.iter().zip(&mut phases) {
                *phase = g.at(i);
                let j = (i ^ g.x) as usize;
                sum = sum
                    + Complex {
                        re: re[j],
                        im: im[j],
                    }
                    .phase(4 - *phase);
            }
            let correction = sum * (2. / N as f64);
            for (g, phase) in group.iter().zip(phases) {
                let j = (i ^ g.x) as usize;
                let delta = correction.phase(phase);
                re[j] -= delta.re;
                im[j] -= delta.im;
            }
        }
    }
}

// Four separate slices expose non-aliasing to LLVM.
#[inline(always)]
fn butterfly<const LINEAR: bool, const REAL_AXIS: bool>(
    lo_re: &mut [f64],
    hi_re: &mut [f64],
    lo_im: &mut [f64],
    hi_im: &mut [f64],
    (c, s): (f64, f64),
    z: usize,
    permutation: usize,
) {
    let n = lo_re.len();
    let (hi_re, lo_im, hi_im) = (&mut hi_re[..n], &mut lo_im[..n], &mut hi_im[..n]);
    for i in 0..n {
        let weight = signed(s, i, z);
        let j = if LINEAR { i } else { i ^ permutation };
        let (lr, li, hr, hi) = (lo_re[i], lo_im[i], hi_re[j], hi_im[j]);
        if REAL_AXIS {
            lo_re[i] = c * lr + weight * hi;
            lo_im[i] = c * li - weight * hr;
            hi_re[j] = c * hr + weight * li;
            hi_im[j] = c * hi - weight * lr;
        } else {
            lo_re[i] = c * lr - weight * hr;
            lo_im[i] = c * li - weight * hi;
            hi_re[j] = c * hr + weight * lr;
            hi_im[j] = c * hi + weight * li;
        }
    }
}
