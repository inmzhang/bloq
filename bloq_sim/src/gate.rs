use crate::PauliBasis;

macro_rules! single_qubit_gates {
    ($($gate:ident, $inverse:ident, $x:ident $sx:literal, $z:ident $sz:literal;)*) => {
        /// The 23 nonidentity single-qubit Cliffords, with Stim-style names.
        /// Each signed image specifies the conjugation `P ↦ G P G†`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Gate1Q {
            $(
                #[doc = concat!("Maps X to ", $sx, stringify!($x), " and Z to ", $sz, stringify!($z), ".")]
                $gate,
            )*
        }

        impl Gate1Q {
            /// Images of X and Z as (axis, negative sign) pairs.
            #[must_use]
            pub const fn images(self) -> ((PauliBasis, bool), (PauliBasis, bool)) {
                match self {
                    $(Self::$gate => ((PauliBasis::$x, $sx.as_bytes()[0]==b'-'), (PauliBasis::$z, $sz.as_bytes()[0]==b'-')),)*
                }
            }

            /// The unique Clifford undoing this gate up to global phase.
            #[must_use]
            pub const fn inverse(self) -> Self {
                match self { $(Self::$gate => Self::$inverse,)* }
            }
        }
    }
}

single_qubit_gates! {
    X, X, X "+", Z "-";
    Y, Y, X "-", Z "-";
    Z, Z, X "-", Z "+";
    H, H, Z "+", X "+";
    S, SDag, Y "+", Z "+";
    SDag, S, Y "-", Z "+";
    SqrtX, SqrtXDag, X "+", Y "-";
    SqrtXDag, SqrtX, X "+", Y "+";
    SqrtY, SqrtYDag, Z "-", X "+";
    SqrtYDag, SqrtY, Z "+", X "-";
    Hxy, Hxy, Y "+", Z "-";
    Hyz, Hyz, X "-", Y "+";
    Hnxy, Hnxy, Y "-", Z "-";
    Hnxz, Hnxz, Z "-", X "-";
    Hnyz, Hnyz, X "-", Y "-";
    Cxyz, Czyx, Y "+", X "+";
    Czyx, Cxyz, Z "+", Y "+";
    Cnxyz, Czynx, Y "-", X "-";
    Cxnyz, Cznyx, Y "-", X "+";
    Cxynz, Cnzyx, Y "+", X "-";
    Cnzyx, Cxynz, Z "-", Y "-";
    Cznyx, Cxnyz, Z "+", Y "-";
    Czynx, Cnxyz, Z "-", Y "+";
}
