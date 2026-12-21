//! Parse each instruction once, keeping repeat bodies compact. Tags borrow
//! their escaped spelling so a literal '#' never starts a comment inside one.

use super::{Gate, Instruction, MAX_NUMBER_LEN, Op, StimRemapError, TARGET_MAX, Target};
use crate::MAX_REPEAT_DEPTH;

pub(super) fn parse(text: &str) -> Result<Vec<Op<'_>>, StimRemapError> {
    let mut parser = Parser {
        rest: text,
        line: 1,
    };
    parser.block(0).map_err(|reason| StimRemapError::Parse {
        line: parser.line,
        reason,
    })
}

struct Parser<'a> {
    rest: &'a str,
    line: usize,
}

impl<'a> Parser<'a> {
    fn eat(&mut self, prefix: &str) -> bool {
        if let Some(tail) = self.rest.strip_prefix(prefix) {
            self.rest = tail;
            true
        } else {
            false
        }
    }

    /// All scanned tokens are ASCII. A non-ASCII byte starts a new character.
    fn take(&mut self, accepts: impl Fn(u8) -> bool) -> &'a str {
        let n = self.rest.bytes().take_while(|&b| accepts(b)).count();
        let (token, tail) = self.rest.split_at(n);
        self.rest = tail;
        token
    }

    fn skip_lines(&mut self) {
        loop {
            // Stim also accepts vertical tabs between instructions.
            self.take(|b| matches!(b, b' ' | b'\t' | b'\r' | 0x0b | 0x0c));
            if self.rest.starts_with('#') {
                self.rest = &self.rest[self.rest.find('\n').unwrap_or(self.rest.len())..];
            }
            if !self.eat("\n") {
                return;
            }
            self.line += 1;
        }
    }

    fn block(&mut self, depth: usize) -> Result<Vec<Op<'a>>, String> {
        if depth > MAX_REPEAT_DEPTH {
            return Err(format!(
                "Stim repeat nesting depth {depth} exceeds the limit of {MAX_REPEAT_DEPTH}"
            ));
        }
        let mut ops = Vec::new();
        loop {
            self.skip_lines();
            if self.rest.is_empty() {
                if depth != 0 {
                    return Err("Unterminated block. Got a '{' without an eventual '}'.".into());
                }
                break;
            }
            if self.eat("}") {
                if depth == 0 {
                    return Err("Uninitiated block. Got a '}' without a '{'.".into());
                }
                break;
            }

            let name = self.take(|b| b.is_ascii_alphanumeric() || b == b'_');
            let gate = Gate::lookup(name)
                .or_else(|| Gate::lookup(&name.to_ascii_uppercase()))
                .ok_or_else(|| format!("Gate not found: '{name}'"))?;
            let tag = self.tag()?;
            let args = self.arguments(gate.name)?;
            if gate.name == "REPEAT" {
                if !self.space() {
                    return Err("Targets must be separated by spacing.".into());
                }
                let count = self
                    .take(|b| b.is_ascii_digit())
                    .parse::<i64>()
                    .map_err(|_| "Expected a repeat count fitting 63 bits.")?;
                self.space();
                if !self.eat("{") {
                    return Err("Missing '{' at start of REPEAT block.".into());
                }
                let body = self.block(depth + 1)?;
                // A zero count still requires a syntactically valid body.
                if count != 0 && !body.is_empty() {
                    ops.push(Op::Repeat(count as u64, body));
                }
                continue;
            }

            let mut targets = Vec::new();
            let mut need_space = true;
            loop {
                let separated = self.space();
                if self.rest.is_empty() || self.rest.starts_with(['#', '\n']) {
                    break;
                }
                if need_space && !separated && !self.rest.starts_with('*') {
                    return Err("Targets must be separated by spacing.".into());
                }
                let target = if gate.name == "MPAD" {
                    match self.index()? {
                        bit @ 0..=1 => Target::PadBit(bit as u8),
                        _ => return Err("MPAD targets must be 0 or 1.".into()),
                    }
                } else {
                    self.target()?
                };
                need_space = target != Target::Combiner;
                targets.push(target);
            }
            gate.check_args(&args)?;
            let measurements = gate.measurements(&targets)?;
            ops.push(Op::Instruction(Instruction {
                gate,
                tag,
                args,
                targets,
                measurements,
            }));
        }
        Ok(ops)
    }

    fn space(&mut self) -> bool {
        !self.take(|b| matches!(b, b' ' | b'\t' | b'\r')).is_empty()
    }

    fn tag(&mut self) -> Result<&'a str, String> {
        if !self.eat("[") {
            return Ok("");
        }
        let end = self
            .rest
            .find([']', '\n', '\r'])
            .filter(|&i| self.rest.as_bytes()[i] == b']')
            .ok_or("A tag wasn't closed with ']' before the end of the line.")?;
        let tag = &self.rest[..end];
        self.rest = &self.rest[end + 1..];
        let mut bytes = tag.bytes();
        while let Some(b) = bytes.next() {
            if b == b'\\' && !matches!(bytes.next(), Some(b'B' | b'C' | b'r' | b'n')) {
                return Err(
                    r"Unrecognized escape sequence in tag. Expected \B, \C, \r or \n.".into(),
                );
            }
        }
        Ok(tag)
    }

    fn arguments(&mut self, name: &str) -> Result<Vec<f64>, String> {
        let mut args = Vec::new();
        if self.eat("(") {
            loop {
                self.rest = self.rest.trim_start_matches([' ', '\t']);
                let token =
                    self.take(|b| matches!(b, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E'));
                // Stim reads an empty numeric field (including "()") as zero.
                let value = if token.is_empty() {
                    0.0
                } else {
                    token
                        .parse::<f64>()
                        .ok()
                        .filter(|v| v.is_finite() && token.len() <= MAX_NUMBER_LEN)
                        .ok_or_else(|| format!("Not a real number: {token}"))?
                };
                args.push(value);
                self.rest = self.rest.trim_start_matches([' ', '\t']);
                if self.eat(")") {
                    break;
                }
                if !self.eat(",") {
                    return Err(format!(
                        "Parens arguments for '{name}' didn't end with a ')'."
                    ));
                }
            }
        }
        Ok(args)
    }

    fn index(&mut self) -> Result<u32, String> {
        let digits = self.take(|b| b.is_ascii_digit());
        if digits.is_empty() {
            return Err("Expected a digit in a target.".into());
        }
        digits
            .parse::<u32>()
            .ok()
            .filter(|&n| n <= TARGET_MAX)
            .ok_or_else(|| "Number too large.".into())
    }

    fn target(&mut self) -> Result<Target, String> {
        if self.eat("*") {
            return Ok(Target::Combiner);
        }
        if self.eat("rec[-") {
            let lookback = self.index()?;
            if !self.eat("]") {
                return Err("Expected a record argument like 'rec[-1]'.".into());
            }
            if lookback == 0 {
                return Err("Measurement record lookback must be positive.".into());
            }
            return Ok(Target::Record(-(lookback as i32)));
        }
        if self.eat("sweep[") {
            let bit = self.index()?;
            if !self.eat("]") {
                return Err("Expected a sweep bit argument like 'sweep[5]'.".into());
            }
            return Ok(Target::Sweep(bit));
        }

        let inverted = self.eat("!");
        let pauli = match self.rest.as_bytes().first().map(u8::to_ascii_uppercase) {
            Some(axis @ (b'X' | b'Y' | b'Z')) => {
                self.rest = &self.rest[1..];
                Some(axis)
            }
            Some(b'0'..=b'9') => None,
            _ => {
                return Err(
                    "Expected a qubit, Pauli, rec[-k], sweep[k] or combiner target.".into(),
                );
            }
        };
        Ok(Target::Qubit {
            index: self.index()?,
            pauli,
            inverted,
        })
    }
}
