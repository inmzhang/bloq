//! The circuit grammar needs argument arity, legal targets and result counts.
//! Simulator matrices, gate decompositions and noise models play no role here.

use super::Target;

#[derive(Debug, Clone, Copy)]
enum Arguments {
    None,
    Coordinates,
    Observable,
    OptionalProbability,
    Probabilities(usize),
    AnyProbabilities,
}

#[derive(Debug, Clone, Copy)]
enum Operands {
    NoTargets,
    Qubits,
    Pairs,
    ControlledPairs,
    Measurement,
    PairMeasurement,
    Products,
    PauliString,
    Records,
    Observable,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Gate {
    pub name: &'static str,
    args: Arguments,
    operands: Operands,
}

impl Gate {
    pub(super) fn lookup(name: &str) -> Option<Self> {
        // Keep the canonical name, aliases and validation rules together.
        // Canonical input needs no case conversion or string allocation.
        macro_rules! gates {
            ($($targets:ident, $args:expr => $($canonical:literal $(| $alias:literal)*),+;)+) => {
                match name {
                    $($($canonical $(| $alias)* => Some(Self {
                        name: $canonical,
                        args: $args,
                        operands: Operands::$targets,
                    })),+ ,)+
                    _ => None,
                }
            };
        }
        use Arguments::{AnyProbabilities, Coordinates, OptionalProbability, Probabilities};
        gates! {
            NoTargets, Arguments::None => "REPEAT", "TICK";
            NoTargets, Coordinates => "SHIFT_COORDS";
            Qubits, Coordinates => "QUBIT_COORDS";
            Records, Coordinates => "DETECTOR";
            Observable, Arguments::Observable => "OBSERVABLE_INCLUDE";

            Qubits, Arguments::None =>
                "I", "X", "Y", "Z", "R" | "RZ", "RX", "RY",
                "H" | "H_XZ", "H_XY", "H_YZ", "H_NXY", "H_NXZ", "H_NYZ",
                "S" | "SQRT_Z", "S_DAG" | "SQRT_Z_DAG",
                "SQRT_X", "SQRT_X_DAG", "SQRT_Y", "SQRT_Y_DAG",
                "C_XYZ", "C_ZYX", "C_NXYZ", "C_XNYZ", "C_XYNZ", "C_NZYX", "C_ZNYX", "C_ZYNX";
            Pairs, Arguments::None =>
                "II", "XCX", "XCY", "YCX", "YCY", "SWAP", "ISWAP", "ISWAP_DAG",
                "CXSWAP", "SWAPCX", "CZSWAP" | "SWAPCZ",
                "SQRT_XX", "SQRT_XX_DAG", "SQRT_YY", "SQRT_YY_DAG", "SQRT_ZZ", "SQRT_ZZ_DAG";
            ControlledPairs, Arguments::None =>
                "CX" | "CNOT" | "ZCX", "CY" | "ZCY", "CZ" | "ZCZ", "XCZ", "YCZ";
            Products, Arguments::None => "SPP", "SPP_DAG";

            // MEASURE and underscored measurement names are Bloq input aliases.
            Measurement, OptionalProbability =>
                "M" | "MZ" | "MEASURE" | "M_Z", "MX" | "M_X", "MY" | "M_Y",
                "MR" | "MRZ" | "MR_Z", "MRX" | "MR_X", "MRY" | "MR_Y", "MPAD";
            PairMeasurement, OptionalProbability => "MXX", "MYY", "MZZ";
            Products, OptionalProbability => "MPP";
            Measurement, Probabilities(1) => "HERALDED_ERASE";
            Measurement, Probabilities(4) => "HERALDED_PAULI_CHANNEL_1";

            Qubits, Probabilities(1) => "X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1";
            Pairs, Probabilities(1) => "DEPOLARIZE2";
            Qubits, AnyProbabilities => "I_ERROR";
            Pairs, AnyProbabilities => "II_ERROR";
            Qubits, Probabilities(3) => "PAULI_CHANNEL_1";
            Pairs, Probabilities(15) => "PAULI_CHANNEL_2";
            PauliString, Probabilities(1) => "E" | "CORRELATED_ERROR", "ELSE_CORRELATED_ERROR";
        }
    }

    pub(super) fn can_fuse(self) -> bool {
        !matches!(
            self.name,
            "TICK"
                | "QUBIT_COORDS"
                | "DETECTOR"
                | "OBSERVABLE_INCLUDE"
                | "E"
                | "ELSE_CORRELATED_ERROR"
        )
    }

    pub(super) fn check_args(self, args: &[f64]) -> Result<(), String> {
        let name = self.name;
        let n = args.len();
        let expected = match self.args {
            Arguments::None if n != 0 => Some(0),
            Arguments::Observable if n != 1 => Some(1),
            Arguments::Probabilities(count) if n != count => Some(count),
            Arguments::OptionalProbability if n > 1 => {
                return Err(format!(
                    "Gate {name} was given {n} parens arguments but takes 0 or 1 parens arguments."
                ));
            }
            _ => None,
        };
        if let Some(count) = expected {
            return Err(format!(
                "Gate {name} was given {n} parens arguments but takes {count} parens arguments."
            ));
        }
        match self.args {
            Arguments::Observable if args[0] < 0.0 || args[0].fract() != 0.0 => Err(format!(
                "Gate {name} only takes non-negative integer arguments."
            )),
            Arguments::Probabilities(_)
            | Arguments::OptionalProbability
            | Arguments::AnyProbabilities => {
                if args.iter().any(|v| !(0.0..=1.0).contains(v)) {
                    return Err(format!("Gate {name} only takes probability arguments."));
                }
                if args.iter().sum::<f64>() > 1.0000001 {
                    return Err(format!(
                        "The disjoint probability arguments given to gate {name} sum to more than 1."
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Validate before any target is skipped, mapped or combined with another row.
    pub(super) fn measurements(self, targets: &[Target]) -> Result<usize, String> {
        use Operands::*;
        use Target::{Combiner, Qubit, Record, Sweep};
        let name = self.name;
        if matches!(self.operands, Pairs | ControlledPairs | PairMeasurement) {
            let (pairs, odd) = targets.as_chunks::<2>();
            if !odd.is_empty() {
                return Err(format!(
                    "Two qubit gate {name} requires an even number of targets."
                ));
            }
            for pair in pairs {
                if pair[0] == pair[1] {
                    return Err(format!(
                        "The two qubit gate {name} was applied to the same target twice."
                    ));
                }
            }
        }
        let mut products = 0;
        let mut after_combiner = false;
        for &target in targets {
            let plain = matches!(
                target,
                Qubit {
                    pauli: None,
                    inverted: false,
                    ..
                }
            );
            let valid = match self.operands {
                NoTargets => return Err(format!("Gate {name} takes no targets.")),
                Qubits | Pairs => plain,
                ControlledPairs => plain || matches!(target, Record(_) | Sweep(_)),
                Measurement if name == "MPAD" => matches!(target, Target::PadBit(_)),
                Measurement | PairMeasurement => matches!(target, Qubit { pauli: None, .. }),
                Records => matches!(target, Record(_)),
                Observable => matches!(target, Record(_) | Qubit { pauli: Some(_), .. }),
                PauliString => matches!(target, Combiner | Qubit { pauli: Some(_), .. }),
                Products => {
                    let combiner = target == Combiner;
                    if combiner && (products == 0 || after_combiner) {
                        return Err(format!(
                            "Gate {name} needs combiners between Pauli targets."
                        ));
                    }
                    if !combiner && !after_combiner {
                        products += 1;
                    }
                    after_combiner = combiner;
                    combiner || matches!(target, Qubit { pauli: Some(_), .. })
                }
            };
            if !valid {
                return Err(format!("Invalid target for gate {name}."));
            }
        }
        if after_combiner {
            return Err(format!("Gate {name} ends with a combiner."));
        }
        Ok(match self.operands {
            Measurement => targets.len(),
            PairMeasurement => targets.len() / 2,
            Products if name == "MPP" => products,
            _ => 0,
        })
    }
}
