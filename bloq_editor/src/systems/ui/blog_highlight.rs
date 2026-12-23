//! Line-local BLOG highlighting. Tokens retain source byte boundaries so the
//! diagnostic overlay can split a section without translating cursor indices.

use bevy_egui::egui::{
    Color32, FontId, TextFormat,
    text::{ByteIndex, LayoutJob, LayoutSection},
};

use crate::theme::ThemePalette;

pub(super) fn highlight(source: &str, font: FontId, palette: &ThemePalette) -> LayoutJob {
    // Keep the existing bound on the number of sections laid out per frame.
    if source.is_empty() || source.len() > 64 * 1024 {
        return LayoutJob::simple(source.to_owned(), font, palette.text_primary, f32::INFINITY);
    }
    let mut job = LayoutJob {
        text: source.to_owned(),
        ..LayoutJob::default()
    };
    let mut offset = 0;
    let mut plain = 0;
    let mut append = |start: usize, end: usize, color| {
        if start < end {
            // LayoutJob::append would merge adjacent numbers such as the
            // denominator and signed offset in height=d/3-1.
            job.sections.push(LayoutSection {
                leading_space: 0.0,
                byte_range: ByteIndex(start)..ByteIndex(end),
                format: TextFormat::simple(font.clone(), color),
            });
        }
    };
    for line in source.split_inclusive('\n') {
        tokens(
            line.trim_end_matches(['\r', '\n']),
            palette,
            |start, end, color| {
                append(plain, offset + start, palette.text_primary);
                append(offset + start, offset + end, color);
                plain = offset + end;
            },
        );
        offset += line.len();
    }
    append(plain, source.len(), palette.text_primary);
    job
}

fn one_of(word: &str, choices: &[&str]) -> bool {
    choices.iter().any(|other| word.eq_ignore_ascii_case(other))
}

fn arrow(text: &str) -> bool {
    text.starts_with("->") || text.starts_with("-H>") || text.starts_with("-h>")
}

// Keep qualified names and resources intact, but stop before a spaceless arrow.
fn word(text: &str) -> &str {
    let len = text
        .bytes()
        .enumerate()
        .take_while(|&(i, c)| {
            c.is_ascii_alphanumeric()
                || matches!(c, b'_' | b'/' | b'.' | b'+')
                || (c == b'-' && !arrow(&text[i..]))
        })
        .count();
    &text[..len]
}

fn number(text: &str) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit());
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    match unsigned.split_once('.') {
        Some((whole, fraction)) => digits(whole) && digits(fraction),
        None => digits(unsigned),
    }
}

fn statement(name: &str, tail: &str) -> bool {
    let next = tail.trim_start();
    if next.len() == tail.len() {
        return false;
    }
    let identifier = next.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_');
    if name.eq_ignore_ascii_case("module") && identifier {
        let id = word(next);
        !id.contains(['/', '.']) && next[id.len()..].trim_start().starts_with('{')
    } else {
        (name.eq_ignore_ascii_case("import") && next.starts_with('"'))
            || (one_of(name, &["in", "out"]) && identifier)
            || (name.eq_ignore_ascii_case("discard") && word(next).eq_ignore_ascii_case("if"))
    }
}

fn tokens(line: &str, p: &ThemePalette, mut emit: impl FnMut(usize, usize, Color32)) {
    let first = line.trim_start();
    let after_id = first.trim_start_matches(|c: char| c.is_ascii_digit());
    let kind = after_id
        .trim_start()
        .strip_prefix(':')
        .filter(|_| first.len() != after_id.len())
        .map(|tail| tail.trim_start().len());
    let mut block = false;
    let mut modifier = "";
    let mut rest = first;
    while let Some(c) = rest.chars().next() {
        let start = line.len() - rest.len();
        let mut len = c.len_utf8();
        // A modifier spans its assignment and whitespace. Only a recognized
        // height component can extend it across another token.
        let value = if c.is_whitespace() || (c == '=' && !rest.starts_with("=>")) {
            ""
        } else {
            std::mem::take(&mut modifier)
        };
        let height = value.eq_ignore_ascii_case("height");
        let color = match c {
            '#' => {
                emit(start, line.len(), p.text_dim);
                break;
            }
            '"' | '<' => {
                let close = if c == '"' { '"' } else { '>' };
                rest[1..].find([c, close]).and_then(|end| {
                    if !rest[end + 1..].starts_with(close) {
                        return None;
                    }
                    len = end + 2;
                    (c == '"' || end > 0).then_some(p.success)
                })
            }
            '-' if arrow(rest) => {
                len = if rest.starts_with("->") { 2 } else { 3 };
                Some(p.accent_warn)
            }
            '=' if rest.starts_with("=>") => {
                len = 2;
                Some(p.accent_warn)
            }
            '@' | '!' | '&' | '|' | '^' | '=' => Some(p.accent_warn),
            _ if c.is_whitespace() => None,
            _ if height && c.is_ascii_digit() => {
                len = rest.bytes().take_while(u8::is_ascii_digit).count();
                modifier = value;
                Some(p.orange)
            }
            'd' | 'D'
                if height
                    && !rest[1..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') =>
            {
                modifier = value;
                Some(p.accent_secondary)
            }
            '/' if height => {
                modifier = value;
                None
            }
            '+' | '-'
                if height
                    && rest[1..]
                        .trim_start()
                        .starts_with(|c: char| c.is_ascii_digit()) =>
            {
                let digits = rest[1..].trim_start();
                len = rest.len() - digits.len()
                    + digits.bytes().take_while(u8::is_ascii_digit).count();
                Some(p.orange)
            }
            _ => {
                let token = word(rest);
                if token.is_empty() {
                    rest = &rest[len..];
                    continue;
                }
                len = token.len();
                let tail = &rest[len..];
                if one_of(
                    token,
                    &[
                        "BLOG", "branch", "false", "true", "measure", "resolve", "feedback", "if",
                    ],
                ) || (rest.len() == first.len() && statement(token, tail))
                    || (Some(rest.len()) == kind
                        && one_of(token, &["walk", "rotate"])
                        && tail.starts_with(char::is_whitespace))
                {
                    Some(p.accent_primary)
                } else if Some(rest.len()) == kind
                    && one_of(
                        token,
                        &[
                            "Port", "T", "Y", "X", "Z", "XY", "YX", "XZ", "ZX", "YZ", "ZY", "XZZ",
                            "ZXZ", "ZZX", "ZXX", "XZX", "XXZ",
                        ],
                    )
                {
                    block = true;
                    Some(p.accent_secondary)
                } else if block
                    && one_of(token, &["role", "height", "color"])
                    && tail.trim_start().starts_with('=')
                {
                    modifier = token;
                    Some(p.accent_primary)
                } else if value.eq_ignore_ascii_case("role")
                    && one_of(token, &["auto", "input", "output", "multiplex"])
                {
                    Some(p.accent_secondary)
                } else if number(token)
                    || (value.eq_ignore_ascii_case("color")
                        && len == 6
                        && token.bytes().all(|c| c.is_ascii_hexdigit()))
                {
                    Some(p.orange)
                } else if one_of(token, &["+X", "-X", "+Y", "-Y", "+Z", "-Z"]) {
                    Some(p.accent_warn)
                } else {
                    None
                }
            }
        };
        if let Some(color) = color {
            emit(start, start + len, color);
        }
        rest = &rest[len..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::theme::{ThemePreset, palette};
    use bevy_egui::egui;
    use std::collections::HashSet;

    #[test]
    fn blog_syntax_highlights_language_tokens() {
        let source = "BLOG 1.0\nimport \"child.blog\" as Child\nmodule main {\n  in enabled\n  out done = target.done\n  module = input-bit\n  Port = input-bit\n  height = input-bit\n  role = input-bit\n  ccz/1 = input-bit\n  module-name = input-bit\n  Port-value = input-bit\n  axis+X-name = input-bit\n  source: Child @ [0, 0, 0]\n  target: Child @ [0, 0, 1]\n  0: Port [0, 0, 0] role=output <q>\n  1: ZXZ [1, 0, 0] height=2d/3-1\n  0 -> +X\n  source.q -H> target.q\n  enabled => target.enabled\n}\n";
        let job = highlight(source, FontId::monospace(13.0), palette(ThemePreset::Light));
        let colors = job
            .sections
            .iter()
            .map(|section| section.format.color)
            .collect::<HashSet<_>>();

        assert!(colors.len() >= 3, "BLOG tokens should use distinct colors");
        let color_at = |byte: usize| {
            job.sections
                .iter()
                .find(|section| section.byte_range.contains(&egui::text::ByteIndex(byte)))
                .expect("byte is styled")
                .format
                .color
        };
        assert_ne!(
            color_at(source.find("module main").unwrap()),
            color_at(source.find("module-name").unwrap())
        );
        assert_ne!(
            color_at(source.find("Port [").unwrap()),
            color_at(source.find("Port-value").unwrap())
        );
        let plain = color_at(source.find("input-bit").unwrap());
        assert_eq!(color_at(source.find("module =").unwrap()), plain);
        assert_eq!(color_at(source.find("Port =").unwrap()), plain);
        assert_eq!(color_at(source.find("height =").unwrap()), plain);
        assert_eq!(color_at(source.find("role =").unwrap()), plain);
        let resource = source.find("ccz/1").unwrap();
        assert_eq!(color_at(resource), color_at(resource + 4));
        let direction = source.find("+X\n").unwrap();
        let embedded_direction = source.find("+X-name").unwrap();
        assert!(job.sections.iter().any(|section| {
            section.byte_range.start == egui::text::ByteIndex(direction)
                && section.byte_range.end == egui::text::ByteIndex(direction + 2)
        }));
        assert!(!job.sections.iter().any(|section| {
            section.byte_range.start == egui::text::ByteIndex(embedded_direction)
                && section.byte_range.end == egui::text::ByteIndex(embedded_direction + 2)
        }));
        let at = source.find('@').unwrap();
        assert!(job.sections.iter().any(|section| {
            section.byte_range.start == egui::text::ByteIndex(at)
                && section.byte_range.end == egui::text::ByteIndex(at + 1)
        }));
        let modifier = source.find("role=output").unwrap();
        let height = source.find("height=2d/3-1").unwrap();
        for (start, len) in [
            (modifier + 5, 6),
            (height + 7, 1),
            (height + 10, 1),
            (height + 11, 2),
        ] {
            assert!(job.sections.iter().any(|section| {
                section.byte_range.start == egui::text::ByteIndex(start)
                    && section.byte_range.end == egui::text::ByteIndex(start + len)
                    && section.format.color != plain
            }));
        }
    }

    #[test]
    fn unfinished_delimiters_leave_later_tokens_visible() {
        let p = palette(ThemePreset::Light);
        for prefix in ["<unfinished", r#""unfinished"#, "<<tag>"] {
            let line = format!("0: Port [0,0,0] {prefix} role=input # note");
            let mut styled = Vec::new();
            tokens(&line, p, |a, b, color| styled.push((&line[a..b], color)));
            assert!(styled.contains(&("role", p.accent_primary)));
            assert!(styled.contains(&("input", p.accent_secondary)));
            assert!(styled.contains(&("# note", p.text_dim)));
            if prefix == "<<tag>" {
                assert!(styled.contains(&("<tag>", p.success)));
            }
        }
    }

    #[test]
    fn empty_tags_and_tokens_after_height_keep_their_own_style() {
        let p = palette(ThemePreset::Light);
        for (tail, expected) in [
            ("<>", None),
            ("<name>", Some(p.success)),
            ("done", None),
            ("+X", Some(p.accent_warn)),
            ("-Y", Some(p.accent_warn)),
            ("+ 3", Some(p.orange)),
        ] {
            let line = format!("0: ZXZ [0,0,0] height=2d {tail}");
            let start = line.len() - tail.len();
            let mut styled = Vec::new();
            tokens(&line, p, |a, b, color| {
                if a >= start {
                    styled.push((&line[a..b], color));
                }
            });
            assert_eq!(
                styled,
                expected.map(|color| (tail, color)).as_slice(),
                "{line}"
            );
        }
    }

    #[test]
    fn tokens_are_contextual_and_keep_utf8_offsets() {
        let source = "BLOG 1.0\r\nimport \"λ#1.blog\" as B\nmodule A {\n in b\n out q\n discard if b\n 0: walk XZZ\n 1: rotate Z\n 2: Port [0,-2,3] color=eAb123 <名#1> # 👋\na.out->b.in\nx-H>y\n!a&b|c^d\n}";
        for preset in [ThemePreset::Light, ThemePreset::GruvboxMaterial] {
            let p = palette(preset);
            let job = highlight(source, FontId::monospace(13.0), p);
            assert_eq!(job.text, source);
            let mut end = 0;
            let mut styled = Vec::new();
            for section in &job.sections {
                let start = section.byte_range.start.0;
                assert_eq!(start, end);
                end = section.byte_range.end.0;
                styled.push((&source[start..end], section.format.color));
            }
            assert_eq!(end, source.len());
            for (tokens, color) in [
                (
                    &[
                        "BLOG", "import", "module", "in", "out", "discard", "if", "walk", "rotate",
                        "color",
                    ][..],
                    p.accent_primary,
                ),
                (&["1.0", "-2", "eAb123"], p.orange),
                (&["\"λ#1.blog\"", "<名#1>"], p.success),
                (&["# 👋"], p.text_dim),
                (&["->", "-H>", "!", "&", "|", "^"], p.accent_warn),
            ] {
                for token in tokens {
                    assert!(styled.contains(&(token, color)), "missing {token}");
                }
            }
        }
    }
}
