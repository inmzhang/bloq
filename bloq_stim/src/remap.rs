//! Remap Stim text without a native simulator or an expanded circuit copy.

mod gate;
mod parse;

use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use thiserror::Error;

use self::gate::Gate;
use crate::text_utils::push_int;
use crate::{HONEST_T_TAG, write_stim_tag};

// Stim reserves the upper bits of each target for its kind and modifiers.
const TARGET_MAX: u32 = (1 << 24) - 1;
// Stim reads each numeric argument into a 64-byte buffer including the terminator.
const MAX_NUMBER_LEN: usize = 63;

/// Controls for [`remap_stim_circuit`]. All offsets are absolute record indices.
#[derive(Debug, Clone, Copy)]
pub struct StimRemapOptions<'a> {
    /// Canonical uppercase gate names to omit. Skipped results advance only the source.
    pub skip: Option<&'a HashSet<String>>,
    /// Replace tags on S and S_DAG with [`HONEST_T_TAG`].
    pub honest_t: bool,
    /// Rewrite each observable to the given destinations, omitting absent keys.
    pub observable_map: Option<&'a HashMap<u64, Vec<u64>>>,
    /// Initial record mapping. With `None`, preserve all original lookbacks.
    pub measurement_map: Option<&'a HashMap<i64, i64>>,
    /// Number of measurements preceding the source fragment.
    pub source_measurement_start: i64,
    /// Number of measurements preceding the destination fragment.
    pub destination_measurement_start: i64,
    /// Maximum expanded instructions, arguments, targets and tag bytes combined,
    /// including observable fanout. Defaults to 2^26 to bound compact repeat inputs.
    pub max_expanded_items: u64,
}

impl Default for StimRemapOptions<'_> {
    fn default() -> Self {
        Self {
            skip: None,
            honest_t: false,
            observable_map: None,
            measurement_map: None,
            source_measurement_start: 0,
            destination_measurement_start: 0,
            max_expanded_items: 1 << 26,
        }
    }
}

/// A syntax, mapping or resource error in [`remap_stim_circuit`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StimRemapError {
    /// The circuit text does not describe a valid instruction or repeat block.
    #[error("line {line}: {reason}")]
    Parse {
        /// One-based source line.
        line: usize,
        /// Detail of the syntax or gate validation failure.
        reason: String,
    },
    /// A repeated body or observable fanout would exceed the expansion budget.
    #[error("Stim expansion overflowed the limit of {0} items")]
    ExpansionLimit(u64),
    /// Accumulating or applying a coordinate shift produced a non-finite value.
    #[error("Stim coordinate shift overflowed")]
    CoordinateOverflow,
    /// A kept instruction uses a qubit missing from the supplied mapping.
    #[error("unmapped qubit {0}")]
    UnmappedQubit(u32),
    /// A mapped qubit exceeds Stim's 24-bit target range.
    #[error("target value {0} exceeds maximum {TARGET_MAX}")]
    QubitOutOfRange(u32),
    /// No mapping was available for a referenced absolute source record.
    #[error("unmapped measurement record {0}")]
    UnmappedRecord(i64),
    /// An absolute source measurement index overflowed.
    #[error("source measurement index overflowed")]
    SourceOverflow,
    /// An absolute destination measurement index overflowed.
    #[error("destination measurement index overflowed")]
    DestinationOverflow,
    /// Subtracting the destination offset overflowed.
    #[error("destination measurement lookback overflowed")]
    LookbackOverflow,
    /// The destination lookback does not fit the signed record index type.
    #[error("destination measurement lookback does not fit i32")]
    LookbackTooLarge,
    /// The destination lookback is outside the representable past.
    #[error("need -16777215 <= lookback <= -1")]
    InvalidLookback,
    /// The source observable cannot be used as a map key.
    #[error("OBSERVABLE_INCLUDE needs a non-negative integer index fitting u64")]
    InvalidObservable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    Qubit {
        index: u32,
        pauli: Option<u8>,
        inverted: bool,
    },
    Record(i32),
    Sweep(u32),
    PadBit(u8),
    Combiner,
}

struct Instruction<'a> {
    gate: Gate,
    tag: &'a str,
    args: Vec<f64>,
    targets: Vec<Target>,
    measurements: usize,
}

enum Op<'a> {
    Instruction(Instruction<'a>),
    Repeat(u64, Vec<Op<'a>>),
}

impl Instruction<'_> {
    fn fuses_with(&self, other: &Self) -> bool {
        self.gate.can_fuse()
            && self.gate.name == other.gate.name
            && self.args == other.args
            && self.tag == other.tag
    }

    fn destinations<'a>(
        &self,
        options: &StimRemapOptions<'a>,
    ) -> Result<Option<&'a [u64]>, StimRemapError> {
        if self.gate.name == "OBSERVABLE_INCLUDE"
            && let Some(map) = options.observable_map
        {
            // Validation checked integrality and sign. u64::MAX rounds up to 2^64.
            let source = self.args[0];
            if source >= u64::MAX as f64 {
                return Err(StimRemapError::InvalidObservable);
            }
            return Ok(Some(map.get(&(source as u64)).map_or(&[], Vec::as_slice)));
        }
        Ok(None)
    }
}

fn expanded_items(ops: &[Op<'_>], options: &StimRemapOptions<'_>) -> Result<u64, StimRemapError> {
    let limit = options.max_expanded_items;
    let mut total = 0u64;
    for op in ops {
        let (items, copies) = match op {
            Op::Repeat(n, body) => (expanded_items(body, options)?, *n),
            Op::Instruction(row) => {
                let copies = if options
                    .skip
                    .is_some_and(|skip| skip.contains(row.gate.name))
                {
                    1
                } else {
                    row.destinations(options)?
                        .map_or(1, |indices| indices.len().max(1) as u64)
                };
                (
                    1 + row.args.len() as u64 + row.targets.len() as u64 + row.tag.len() as u64,
                    copies,
                )
            }
        };
        total = items
            .checked_mul(copies)
            .and_then(|n| total.checked_add(n))
            .filter(|&n| n <= limit)
            .ok_or(StimRemapError::ExpansionLimit(limit))?;
    }
    Ok(total)
}

/// Flatten a Stim circuit and remap its qubits, observables and measurement records.
///
/// Returns the remapped text and the new absolute record mappings. Supplying
/// even an empty `measurement_map` enables record tracking. The initial map is
/// read-only. Coordinate shifts are folded into detectors and qubit coordinates.
/// MPAD bits are copied literally and each contributes one measurement.
/// Adjacent compatible instructions fuse before filtering and tag replacement.
///
/// Supports up to 64 nested repeats. As extensions to native Stim, a zero count
/// skips a well-formed body and `MEASURE`, `M_X`, `M_Y`, `M_Z` and the underscored
/// `MR` forms normalize to their canonical measurement names.
///
/// # Errors
///
/// Returns [`StimRemapError`] on malformed text, excessive expansion, an
/// unmapped target, an invalid destination or arithmetic overflow.
///
/// ```
/// use std::collections::HashMap;
/// use bloq_stim::{StimRemapOptions, remap_stim_circuit};
///
/// let qubits = HashMap::from([(0, 3)]);
/// let (text, updates) = remap_stim_circuit(
///     "REPEAT 2 {\n M 0\n DETECTOR rec[-1]\n}", &qubits, &StimRemapOptions::default(),
/// )?;
/// assert_eq!(text, "M 3\nDETECTOR rec[-1]\nM 3\nDETECTOR rec[-1]");
/// assert!(updates.is_empty());
/// # Ok::<(), bloq_stim::StimRemapError>(())
/// ```
pub fn remap_stim_circuit(
    text: &str,
    qubit_map: &HashMap<u32, u32>,
    options: &StimRemapOptions<'_>,
) -> Result<(String, HashMap<i64, i64>), StimRemapError> {
    let ops = parse::parse(text)?;
    expanded_items(&ops, options)?;
    let mut writer = Writer {
        options,
        qubit_map,
        source: options.source_measurement_start,
        destination: options.destination_measurement_start,
        updates: HashMap::new(),
        shift: Vec::new(),
        previous: None,
        output: String::with_capacity(text.len()),
    };
    writer.block(&ops)?;
    Ok((writer.output, writer.updates))
}

struct Writer<'a> {
    options: &'a StimRemapOptions<'a>,
    qubit_map: &'a HashMap<u32, u32>,
    source: i64,
    destination: i64,
    updates: HashMap<i64, i64>,
    shift: Vec<f64>,
    previous: Option<&'a Instruction<'a>>,
    output: String,
}

fn shifted_coordinate(value: f64, shift: f64) -> Result<f64, StimRemapError> {
    let result = value + shift;
    if result.is_finite() {
        Ok(result)
    } else {
        Err(StimRemapError::CoordinateOverflow)
    }
}

fn write_number(output: &mut String, value: f64) {
    let start = output.len();
    write!(output, "{value}").expect("writing to a String is infallible");
    if output.len() - start > MAX_NUMBER_LEN {
        output.truncate(start);
        write!(output, "{value:e}").expect("writing to a String is infallible");
    }
}

impl<'a> Writer<'a> {
    fn block(&mut self, ops: &'a [Op<'a>]) -> Result<(), StimRemapError> {
        for op in ops {
            match op {
                Op::Repeat(count, body) => {
                    for _ in 0..*count {
                        self.block(body)?;
                    }
                }
                Op::Instruction(row) => self.instruction(row)?,
            }
        }
        Ok(())
    }

    fn instruction(&mut self, row: &'a Instruction<'a>) -> Result<(), StimRemapError> {
        let name = row.gate.name;
        if name == "SHIFT_COORDS" {
            if self.shift.len() < row.args.len() {
                self.shift.resize(row.args.len(), 0.0);
            }
            for (shift, delta) in self.shift.iter_mut().zip(&row.args) {
                *shift = shifted_coordinate(*shift, *delta)?;
            }
            return Ok(());
        }

        // Stim first flattens and fuses. Skipped gates can prevent fusion,
        // while a SHIFT_COORDS between otherwise equal gates disappears.
        let fused = self
            .previous
            .replace(row)
            .is_some_and(|prev| row.fuses_with(prev));
        let produced =
            i64::try_from(row.measurements).map_err(|_| StimRemapError::SourceOverflow)?;
        let source_end = self
            .source
            .checked_add(produced)
            .ok_or(StimRemapError::SourceOverflow)?;
        if self.options.skip.is_some_and(|skip| skip.contains(name)) {
            self.source = source_end;
            return Ok(());
        }

        if let Some(destinations) = row.destinations(self.options)? {
            // Even a dropped observable must have valid source targets.
            let start = self.output.len();
            self.targets(&row.targets)?;
            let targets = self.output.split_off(start);
            for &index in destinations {
                self.header(row, Some(index))?;
                self.output.push_str(&targets);
            }
            return Ok(());
        }

        if !fused {
            self.header(row, None)?;
        }
        self.targets(&row.targets)?;
        let destination_end = self
            .destination
            .checked_add(produced)
            .ok_or(StimRemapError::DestinationOverflow)?;
        if self.options.measurement_map.is_some() {
            self.updates
                .extend((self.source..source_end).zip(self.destination..destination_end));
        }
        self.source = source_end;
        self.destination = destination_end;
        Ok(())
    }

    fn header(
        &mut self,
        row: &Instruction<'_>,
        observable: Option<u64>,
    ) -> Result<(), StimRemapError> {
        let output = &mut self.output;
        if !output.is_empty() {
            output.push('\n');
        }
        let name = row.gate.name;
        output.push_str(name);
        if self.options.honest_t && matches!(name, "S" | "S_DAG") {
            write_stim_tag(output, HONEST_T_TAG);
        } else if !row.tag.is_empty() {
            // The parser retained and validated the original escape sequences.
            output.push('[');
            output.push_str(row.tag);
            output.push(']');
        }
        if !row.args.is_empty() {
            output.push('(');
            if let Some(index) = observable {
                push_int(output, index);
            } else {
                for (index, &value) in row.args.iter().enumerate() {
                    if index != 0 {
                        output.push(',');
                    }
                    let value = if matches!(name, "DETECTOR" | "QUBIT_COORDS")
                        && let Some(shift) = self.shift.get(index)
                    {
                        shifted_coordinate(value, *shift)?
                    } else {
                        value
                    };
                    write_number(output, value);
                }
            }
            output.push(')');
        }
        Ok(())
    }

    fn targets(&mut self, targets: &[Target]) -> Result<(), StimRemapError> {
        let mut after_combiner = false;
        for &target in targets {
            if target != Target::Combiner && !after_combiner {
                self.output.push(' ');
            }
            match target {
                Target::Combiner => self.output.push('*'),
                Target::PadBit(bit) => push_int(&mut self.output, bit),
                Target::Sweep(bit) => {
                    self.output.push_str("sweep[");
                    push_int(&mut self.output, bit);
                    self.output.push(']');
                }
                Target::Qubit {
                    index,
                    pauli,
                    inverted,
                } => {
                    let &mapped = self
                        .qubit_map
                        .get(&index)
                        .ok_or(StimRemapError::UnmappedQubit(index))?;
                    if mapped > TARGET_MAX {
                        return Err(StimRemapError::QubitOutOfRange(mapped));
                    }
                    if inverted {
                        self.output.push('!');
                    }
                    if let Some(axis) = pauli {
                        self.output.push(char::from(axis));
                    }
                    push_int(&mut self.output, mapped);
                }
                Target::Record(offset) => {
                    let offset = self.lookback(offset)?;
                    self.output.push_str("rec[");
                    push_int(&mut self.output, offset);
                    self.output.push(']');
                }
            }
            after_combiner = target == Target::Combiner;
        }
        Ok(())
    }

    fn lookback(&self, offset: i32) -> Result<i32, StimRemapError> {
        let Some(initial) = self.options.measurement_map else {
            return Ok(offset);
        };
        let record = self
            .source
            .checked_add(i64::from(offset))
            .ok_or(StimRemapError::SourceOverflow)?;
        let mapped = self
            .updates
            .get(&record)
            .or_else(|| initial.get(&record))
            .ok_or(StimRemapError::UnmappedRecord(record))?;
        let lookback = mapped
            .checked_sub(self.destination)
            .ok_or(StimRemapError::LookbackOverflow)?;
        let lookback = i32::try_from(lookback).map_err(|_| StimRemapError::LookbackTooLarge)?;
        if !(-(TARGET_MAX as i32)..0).contains(&lookback) {
            return Err(StimRemapError::InvalidLookback);
        }
        Ok(lookback)
    }
}
