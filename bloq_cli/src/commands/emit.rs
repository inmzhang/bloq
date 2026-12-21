use color_eyre::eyre::{self, WrapErr};

use crate::terminal;
use crate::{BuiltInBackend, EmitCmd};

use super::atomic_write;

/// Emit a backend target from a saved Bloq IR program.
///
/// The counterpart to `compile`, which goes from a `.blog` block graph to the
/// same targets in one step. Splitting the two lets a compiled program be
/// stored once and re-emitted — and makes IR-to-IR codec conversion fall out
/// for free.
pub(crate) fn run(options: EmitCmd, quiet: bool) -> eyre::Result<()> {
    if options.align_moments && options.backend != BuiltInBackend::Stim {
        eyre::bail!("--align-moments requires --backend stim");
    }
    let input = &options.input;
    let path = options
        .output
        .unwrap_or_else(|| input.with_extension(options.backend.file_extension()));
    if !options.print {
        super::reject_input_output_alias(input, &path)?;
    }
    let program = super::load_bloq_ir(input)?;
    let trust = if options.validate {
        bloq_stim::InputTrust::Checked
    } else {
        bloq_stim::InputTrust::Trusted
    };
    // The Stim backend checks only when requested through `trust`. IR exchange
    // codecs do not check, so request the same full gate here explicitly.
    if options.validate && options.backend != BuiltInBackend::Stim {
        program
            .validate()
            .wrap_err_with(|| format!("validate {}", input.display()))?;
    }

    let emitted = options.backend.emit(
        &program,
        &bloq_stim::BloqStimOptions::new()
            .with_trust(trust)
            .with_align_moments(options.align_moments),
    )?;

    if options.print {
        return emitted.write_stdout();
    }

    atomic_write(&path, emitted.bytes())
        .wrap_err_with(|| format!("write output file {}", path.display()))?;
    if !quiet {
        terminal::status(
            "Emitted",
            format!("{} -> {}", input.display(), path.display()),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn emit_roundtrips_shared_readouts_and_rejects_old_versions() {
        let dir = tempdir().unwrap();
        let artifact = |name: &str| dir.path().join(name);
        let convert = |input: &str, output: &str, backend| {
            run(
                EmitCmd {
                    input: artifact(input),
                    backend,
                    output: Some(artifact(output)),
                    print: false,
                    validate: true,
                    align_moments: false,
                },
                true,
            )
        };
        let source = "BLOQIR 2
template t0 {
 circuit {
  M (0,0):m0
 }
}
recipe r0 {
 measurements i0:m0
}
graph {
 n0 quantum {
  instance i0 t0 @ (0,0)
 }
 n1 observable 0 recipes r0
 n2 observable 1 recipes r0
 n0 -> n1 order
 n0 -> n2 order
}
";
        std::fs::write(artifact("in.bloqir"), source).unwrap();
        convert("in.bloqir", "out.bloq", BuiltInBackend::IrBinary).unwrap();
        let bytes = std::fs::read(artifact("out.bloq")).unwrap();
        assert_eq!(&bytes[..5], b"BLOQ\x02");
        convert("out.bloq", "out.bloqir", BuiltInBackend::IrText).unwrap();
        assert_eq!(
            std::fs::read_to_string(artifact("out.bloqir")).unwrap(),
            bloq_ir::Bloq::from_text(source).unwrap().to_text()
        );
        convert("out.bloqir", "out.stim", BuiltInBackend::Stim).unwrap();
        let stim = std::fs::read_to_string(artifact("out.stim")).unwrap();
        for index in [0, 1] {
            assert!(
                stim.contains(&format!("OBSERVABLE_INCLUDE({index}) rec[-1]")),
                "{stim}"
            );
        }
        for (name, header, codec) in [
            ("old.bloqir", "BLOQIR 1\n", "text"),
            ("old.bloq", "BLOQ\x01", "binary"),
            ("renamed.txt", "BLOQIR 1\n", "text"),
            (
                "commented.txt",
                " # comment\n\n# header follows\n BLOQIR 1\n",
                "text",
            ),
            ("tabbed.txt", "BLOQIR\t1\n", "text"),
            ("renamed.bin", "BLOQ\x01", "binary"),
        ] {
            std::fs::write(artifact(name), header).unwrap();
            let error = convert(name, "invalid.stim", BuiltInBackend::Stim).unwrap_err();
            assert!(format!("{error:#}").contains(&format!("unsupported bloq {codec} version 1")));
            assert!(!artifact("invalid.stim").exists());
        }
    }

    #[test]
    fn emit_rejects_an_input_alias_before_decoding() {
        let dir = tempdir().unwrap();
        let input = dir.path().join("broken.bloqir");
        std::fs::write(&input, "not IR").unwrap();
        let error = run(
            EmitCmd {
                input: input.clone(),
                backend: BuiltInBackend::IrText,
                output: None,
                print: false,
                validate: true,
                align_moments: false,
            },
            true,
        )
        .unwrap_err();
        assert!(error.to_string().contains("aliases the input file"));
        assert_eq!(std::fs::read_to_string(input).unwrap(), "not IR");
    }

    #[test]
    fn emit_reports_missing_input_even_when_output_exists() {
        let dir = tempdir().unwrap();
        let input = dir.path().join("missing.bloqir");
        let output = dir.path().join("existing.stim");
        std::fs::write(&output, "TICK\n").unwrap();
        let error = run(
            EmitCmd {
                input: input.clone(),
                backend: BuiltInBackend::Stim,
                output: Some(output.clone()),
                print: false,
                validate: true,
                align_moments: false,
            },
            true,
        )
        .unwrap_err();
        assert_eq!(error.to_string(), format!("read {}", input.display()));
        assert_eq!(std::fs::read_to_string(output).unwrap(), "TICK\n");
    }

    #[test]
    fn align_moments_rejects_ir_backend_before_loading() {
        let options = EmitCmd {
            input: "missing.bloq".into(),
            backend: BuiltInBackend::IrText,
            output: None,
            print: false,
            validate: true,
            align_moments: true,
        };

        let error = run(options, true).expect_err("moment alignment only changes Stim emission");

        assert!(error.to_string().contains("requires --backend stim"));
    }

    #[test]
    fn ir_exchange_runs_full_validation_only_when_requested() {
        let dir = tempdir().expect("create tempdir");
        let input = dir.path().join("invalid.bloqir");
        std::fs::write(&input, "BLOQIR 2\ngraph {\n  n0 compute in0\n}\n")
            .expect("write structurally invalid IR");
        let options = |validate| EmitCmd {
            input: input.clone(),
            backend: BuiltInBackend::IrText,
            output: Some(dir.path().join("roundtrip.bloqir")),
            print: false,
            validate,
            align_moments: false,
        };

        run(options(false), true).expect("IR exchange does not run a full audit");
        assert!(dir.path().join("roundtrip.bloqir").exists());
        let error = run(options(true), true).expect_err("explicit audit rejects invalid IR");
        assert!(format!("{error:?}").contains("WF-11"));
    }
}
