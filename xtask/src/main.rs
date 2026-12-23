//! CLI for inspecting test cases and benchmark workloads.

use std::env;

use color_eyre::eyre::{Result, bail};

use bloq_test::{
    benchmark::{DEFAULT_COMPILE_DISTANCES, benchmark_value, case_slug},
    compile_ready_test_cases, find_test_case,
};

fn main() -> Result<()> {
    color_eyre::install()?;
    run()
}

fn run() -> Result<()> {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("list-scenarios") => {
            let args = args.collect::<Vec<_>>();
            let filter = parse_optional_flag(&args, "--filter")?;
            let case_query = parse_optional_flag(&args, "--case-query")?;
            let filter = filter.map(str::trim).filter(|s| !s.is_empty());
            for prefix in ["compile/runtime", "backend/stim"] {
                for &distance in DEFAULT_COMPILE_DISTANCES {
                    let id = format!("{prefix}/{}", benchmark_value(case_query, distance));
                    let matches = filter.is_none_or(|filter| match filter.strip_prefix('^') {
                        Some(prefix) => id.starts_with(prefix),
                        None => id.contains(filter),
                    });
                    if matches {
                        println!("{id}");
                    }
                }
            }
            Ok(())
        }
        Some("list-cases") => {
            for name in case_names(args)? {
                println!("{name}");
            }
            Ok(())
        }
        Some("show-case") => {
            let Some(name) = args.next() else {
                bail!("usage: cargo run -p xtask -- show-case <exact-case-name>");
            };
            let case = find_test_case(&name)?;
            println!("name: {}", case.id());
            println!("aliases: {}", case.aliases().join(", "));
            println!("fixtures: {}", case.metadata.fixture_ids().join(", "));
            Ok(())
        }
        _ => {
            bail!(
                "usage: cargo run -p xtask -- list-cases [--compile-ready] [--filter <fuzzy-case-query>] [--slugs]\n       cargo run -p xtask -- list-scenarios [--filter <scenario-id-substring>] [--case-query <fuzzy-case-query>]\n       cargo run -p xtask -- show-case <exact-case-name>"
            )
        }
    }
}

/// Only --compile-ready restricts the corpus. Match all aliases before rendering slugs.
fn case_names(mut args: impl Iterator<Item = String>) -> Result<Vec<String>> {
    let mut filter = None;
    let mut compile_ready = false;
    let mut slugs = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--compile-ready" => compile_ready = true,
            "--slugs" => slugs = true,
            "--filter" if filter.is_none() => {
                let Some(query) = args.next().filter(|arg| !arg.starts_with("--")) else {
                    bail!("missing value for --filter");
                };
                filter = Some(query);
            }
            _ => bail!("unexpected list-cases argument {flag:?}"),
        }
    }
    let cases = if compile_ready {
        compile_ready_test_cases(None)?
    } else {
        bloq_test::all_test_cases()?
    };
    Ok(cases
        .into_iter()
        .filter(|case| {
            filter
                .as_deref()
                .is_none_or(|query| case.matches_grep(query))
        })
        .map(|case| {
            if slugs {
                case_slug(case.id())
            } else {
                case.id().to_owned()
            }
        })
        .collect())
}

fn parse_optional_flag<'a>(args: &'a [String], flag: &str) -> Result<Option<&'a str>> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            let Some(value) = iter.next() else {
                bail!("missing value for {flag}");
            };
            return Ok(Some(value));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtering_cases_preserves_the_selected_corpus_and_aliases() {
        let names = |args: &[&str]| case_names(args.iter().map(|arg| (*arg).to_owned())).unwrap();
        let all = names(&[]);
        let ready = names(&["--compile-ready"]);
        assert_eq!(names(&["--filter", ""]), all);
        assert_eq!(names(&["--filter", "", "--compile-ready"]), ready);
        let analysis = all
            .iter()
            .filter(|id| id.contains("one_bit_adder"))
            .cloned()
            .collect::<Vec<_>>();
        assert!(!analysis.is_empty());
        assert_eq!(names(&["--filter", "One Bit Adder"]), analysis);
        assert!(names(&["--compile-ready", "--filter", "one_bit_adder"]).is_empty());
        assert_eq!(
            names(&["--slugs", "--filter", "one_bit_adder"]),
            analysis.iter().map(|id| case_slug(id)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn list_cases_rejects_unknown_flags_and_missing_queries() {
        for (args, expected) in [
            (vec!["--unknown"], "unexpected list-cases argument"),
            (vec!["--filter"], "missing value for --filter"),
            (vec!["--filter", "--slugs"], "missing value for --filter"),
        ] {
            let error = case_names(args.into_iter().map(str::to_owned)).unwrap_err();
            assert!(error.to_string().starts_with(expected));
        }
    }
}
