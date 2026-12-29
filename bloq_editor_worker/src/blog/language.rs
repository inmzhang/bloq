//! Parse, index and complete BLOG without touching UI or renderer state.

use crate::GraphElement;
use bloq_graph::ast::{
    ActionStmt, BranchArmStmt, ConnectEndpointAst, ConnectStmt, DataStmt, Expr as AstExpr,
    InterfaceStmt, MeasureTargetAst, ModularSourceFile, ModuleDef, PipeDef, PipeDst, Ref,
    ResolveTargetDef, SourceFile, Span, Spanned,
};
use bloq_graph::{
    Block, BlockGraph, BlockKind, BranchArm, BranchRegion, Direction, Pipe, PortRole,
    WalkingBoundaryKind, checked_add_position, flatten_module_definition, lower_blog_ast_deferred,
    lower_blog_graph_ast_deferred, parse_blog_program_to_ast, parse_blog_to_ast, qualified_name,
};
use glam::IVec3;
use std::collections::{HashMap, HashSet};
use std::ops::Range;

mod optional_span {
    use super::Span;
    use serde::{Deserialize, Serialize};
    pub(super) fn serialize<S: serde::Serializer>(
        span: &Option<Span>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        span.map(|span| (span.start, span.end))
            .serialize(serializer)
    }
    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<Span>, D::Error> {
        Ok(
            Option::<(u32, u32)>::deserialize(deserializer)?
                .map(|(start, end)| Span { start, end }),
        )
    }
}

/// Parsed BLOG buffer resolved into the graph elements each statement refers
/// to, grouped by the byte offset of the line the statement starts on.
///
/// Parsing is the expensive part, so callers build this once per buffer change
/// and then resolve a hovered cursor with a cheap [`Self::elements_at_line`]
/// lookup instead of reparsing every frame.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
struct BlogElementIndex {
    by_line_start: HashMap<usize, HashSet<GraphElement>>,
    line_starts: Vec<(usize, usize)>,
    char_len: usize,
}

impl BlogElementIndex {
    fn from_source(buffer: &str, source: &ModularSourceFile, program: Option<&BlockGraph>) -> Self {
        let mut by_line_start = HashMap::<usize, HashSet<GraphElement>>::new();
        let direct_pipes = program
            .map(BlockGraph::direct_pipe_endpoints_by_module)
            .unwrap_or_default();
        for module in &source.modules {
            let fallback = if program.is_none() {
                lower_body(&SourceFile {
                    version: source.version.clone(),
                    data_stmts: module.node.data_stmts.clone(),
                    action_stmts: module.node.action_stmts.clone(),
                })
            } else {
                None
            };
            let Some(graph) = program
                .and_then(|program| program.module(&module.node.name.node))
                .map(BlockGraph::local_body)
                .or(fallback.as_ref())
            else {
                continue;
            };
            index_module(
                buffer,
                &module.node,
                graph,
                direct_pipes
                    .get(&module.node.name.node)
                    .map(Vec::as_slice)
                    .unwrap_or_default(),
                &mut by_line_start,
            );
        }
        if let Some(program) = program {
            index_module_instances(buffer, source, program, &mut by_line_start);
        }
        let (line_starts, char_len) = cursor_line_starts(buffer);
        Self {
            by_line_start,
            line_starts,
            char_len,
        }
    }

    fn elements_at_line(&self, line_start: usize) -> Option<&HashSet<GraphElement>> {
        self.by_line_start.get(&line_start)
    }

    fn line_start_at_char(&self, cursor: usize) -> Option<usize> {
        if cursor > self.char_len {
            return None;
        }
        let index = self
            .line_starts
            .partition_point(|&(character, _)| character <= cursor)
            .checked_sub(1)?;
        Some(self.line_starts[index].1)
    }
}

/// Cached diagnostics, symbol index and in-progress completion for one document.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct BlogLanguageState {
    /// Source revision analyzed by the worker.
    pub revision: Option<u64>,
    index: BlogElementIndex,
    /// First parse or lowering error, if any.
    pub diagnostic: Option<BlogDiagnostic>,
    words: CompletionWords,
    /// Caret position in characters.
    pub cursor_char: Option<usize>,
    /// Open list of completion candidates.
    pub completion: Option<CompletionSession>,
}

impl BlogLanguageState {
    /// Invalidate source positions after a keystroke, retaining completion vocabulary.
    pub fn invalidate(&mut self) {
        self.index = BlogElementIndex::default();
        self.diagnostic = None;
        self.completion = None;
    }

    /// Graph elements referenced on the line under a character offset.
    pub fn elements_at_cursor(&self, cursor: usize) -> Option<&HashSet<GraphElement>> {
        self.index
            .elements_at_line(self.index.line_start_at_char(cursor)?)
    }

    /// Rebuild the analysis if this revision has not been seen.
    pub fn refresh(&mut self, buffer: &str, revision: u64) -> bool {
        if self.revision == Some(revision) {
            return false;
        }
        self.revision = Some(revision);
        self.completion = None;
        match parse_blog_program_to_ast(buffer) {
            Ok(source) if source.modules.is_empty() && source.imports.is_empty() => {
                self.refresh_body(
                    buffer,
                    SourceFile {
                        version: source.version,
                        data_stmts: Vec::new(),
                        action_stmts: Vec::new(),
                    },
                );
            }
            Ok(source) => {
                self.words = completion_words(&source);
                match lower_blog_graph_ast_deferred(&source) {
                    Ok(program) => {
                        self.index = BlogElementIndex::from_source(buffer, &source, Some(&program));
                        self.diagnostic = None;
                    }
                    Err(error) => {
                        self.index = BlogElementIndex::from_source(buffer, &source, None);
                        self.diagnostic = Some(BlogDiagnostic {
                            message: error.to_string(),
                            span: error.span(),
                        });
                    }
                }
            }
            Err(program_error) => match parse_blog_to_ast(buffer) {
                Ok(body) => self.refresh_body(buffer, body),
                Err(body_error) => {
                    // Match the graph parser: report the grammar that got furthest.
                    let error = if program_error.span().map(|span| span.start)
                        >= body_error.span().map(|span| span.start)
                    {
                        program_error
                    } else {
                        body_error
                    };
                    self.index = BlogElementIndex::default();
                    self.diagnostic = Some(BlogDiagnostic {
                        message: error.to_string(),
                        span: error.span(),
                    });
                }
            },
        }
        true
    }

    fn refresh_body(&mut self, buffer: &str, body: SourceFile) {
        let graph = lower_blog_ast_deferred(&body, std::iter::empty());
        // A virtual main module reuses indexing/completion without inserting a
        // textual wrapper, which would shift every diagnostic and hover span.
        let span = Span::from_range(0..buffer.len());
        let source = ModularSourceFile {
            version: body.version,
            imports: Vec::new(),
            modules: vec![Spanned::new(
                ModuleDef {
                    name: Spanned::new("main".into(), span),
                    interface_stmts: Vec::new(),
                    instance_stmts: Vec::new(),
                    data_stmts: body.data_stmts,
                    action_stmts: body.action_stmts,
                    connect_stmts: Vec::new(),
                },
                span,
            )],
        };
        self.words = completion_words(&source);
        self.index = BlogElementIndex::from_source(buffer, &source, graph.as_ref().ok());
        self.diagnostic = graph.err().map(|error| BlogDiagnostic {
            message: error.to_string(),
            span: error.span(),
        });
    }

    /// Set the caret, dismissing completions when it moves.
    pub fn update_cursor(&mut self, cursor_char: Option<usize>) -> bool {
        if self.cursor_char == cursor_char {
            return false;
        }
        self.cursor_char = cursor_char;
        self.completion = None;
        true
    }

    /// Start or cycle through context-sensitive suggestions.
    pub fn trigger_completion(&mut self, buffer: &str, step: isize) {
        if let Some(completion) = self.completion.as_mut() {
            completion.cycle(step);
            return;
        }
        self.completion = self
            .cursor_char
            .and_then(|cursor| completion_at(buffer, cursor, &self.words));
        if step < 0
            && let Some(completion) = self.completion.as_mut()
        {
            completion.cycle(step);
        }
    }
}

/// A source diagnostic with an optional byte span.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BlogDiagnostic {
    /// Human-readable error.
    pub message: String,
    #[serde(with = "optional_span")]
    /// Source bytes involved in the error.
    pub span: Option<Span>,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
struct CompletionWords {
    modules: Vec<String>,
    branches: Vec<String>,
    expressions: Vec<String>,
    references: Vec<String>,
}

fn completion_words(source: &ModularSourceFile) -> CompletionWords {
    let interfaces = source
        .modules
        .iter()
        .map(|module| {
            (
                module.node.name.node.as_str(),
                module
                    .node
                    .interface_stmts
                    .iter()
                    .map(|statement| interface_name(&statement.node))
                    .collect::<Vec<_>>(),
            )
        })
        .collect::<HashMap<_, _>>();
    let mut words = CompletionWords::default();
    for module in &source.modules {
        words.modules.push(module.node.name.node.clone());
        for statement in &module.node.data_stmts {
            match &statement.node {
                DataStmt::Branch(branch) => words.branches.push(branch.name.node.clone()),
                DataStmt::Block(_) | DataStmt::Pipe(_) => {}
            }
        }
        for statement in &module.node.action_stmts {
            match &statement.node {
                ActionStmt::Measure(definition) => {
                    words.expressions.push(definition.name.node.clone());
                }
                ActionStmt::Let(definition) => {
                    words.expressions.push(definition.name.node.clone());
                }
                ActionStmt::DiscardIf(_) | ActionStmt::Resolve(_) | ActionStmt::Feedback(_) => {}
            }
        }
        for statement in &module.node.interface_stmts {
            let name = interface_name(&statement.node).to_owned();
            words.references.push(name.clone());
            if matches!(&statement.node, InterfaceStmt::BitInput(_)) {
                words.expressions.push(name);
            }
        }
        for instance in &module.node.instance_stmts {
            if let Some(members) = interfaces.get(instance.node.definition.node.as_str()) {
                for member in members {
                    words
                        .references
                        .push(format!("{}.{member}", instance.node.name.node));
                }
            }
        }
    }
    for group in [
        &mut words.modules,
        &mut words.branches,
        &mut words.expressions,
        &mut words.references,
    ] {
        group.sort_unstable();
        group.dedup();
    }
    words
}

fn interface_name(statement: &InterfaceStmt) -> &str {
    match statement {
        InterfaceStmt::Quantum(port) => &port.name.node,
        InterfaceStmt::BitInput(name) => &name.node,
        InterfaceStmt::BitOutput(output) => &output.name.node,
    }
}

/// A replacement range and its completion candidates.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct CompletionSession {
    /// Byte range to replace in the analyzed source.
    pub replace: Range<usize>,
    /// Available insertions in cycling order.
    pub items: Vec<String>,
    /// Selected entry in the list.
    pub selected: usize,
}

impl CompletionSession {
    fn cycle(&mut self, step: isize) {
        if !self.items.is_empty() {
            self.selected = (self.selected as isize)
                .wrapping_add(step)
                .rem_euclid(self.items.len() as isize) as usize;
        }
    }
}

#[derive(Clone, Copy)]
enum CompletionKind {
    Any,
    Expression,
    Assignment,
    Module,
    Branch,
    Reference,
    Block,
    Walk,
    Basis,
    Rotation,
    GrowthDirection,
    GrowthAxis,
    Axis,
    Modifier,
    Role,
    Height,
    Pauli,
    Direction,
}

fn completion_at(
    buffer: &str,
    cursor_char: usize,
    words: &CompletionWords,
) -> Option<CompletionSession> {
    let cursor = byte_index_at_char(buffer, cursor_char)?;
    let line_start = line_start_of_byte(buffer, cursor);
    let line_to_cursor = &buffer[line_start..cursor];
    if scan_line(line_to_cursor).mode != LineMode::Code {
        return None;
    }
    let replace = completion_range(buffer, cursor);
    let prefix = &buffer[replace.start..cursor];
    let before = &buffer[line_start..replace.start];
    // A dotted prefix can only match a dotted reference, so instance members
    // fall out of the reference list without a category of their own.
    let kind = if prefix.contains('.') {
        CompletionKind::Reference
    } else {
        completion_kind(before)
    };
    if prefix.is_empty() && matches!(kind, CompletionKind::Any) {
        return None;
    }

    let current = &buffer[replace.clone()];
    let mut items = Vec::new();
    collect_completions(kind, prefix, current, words, &mut items);
    (!items.is_empty()).then_some(CompletionSession {
        replace,
        items,
        selected: 0,
    })
}

fn completion_kind(before: &str) -> CompletionKind {
    let trimmed = before.trim_end();
    if ends_with_ascii_case(trimmed, "role=") {
        return CompletionKind::Role;
    }
    if ends_with_ascii_case(trimmed, "height=") {
        return CompletionKind::Height;
    }
    if last_word_is(trimmed, "walk") {
        return CompletionKind::Walk;
    }
    if last_word_is(trimmed, "rotate") {
        return if trimmed.contains('@') {
            CompletionKind::Axis
        } else {
            CompletionKind::Basis
        };
    }
    if is_block_statement(trimmed)
        && let Some((_, spec)) = trimmed.split_once(':')
        && first_word_is(spec, "rotate")
    {
        let mut words = spec.split_ascii_whitespace().skip(1);
        if let Some(basis) = words.next()
            && (basis.eq_ignore_ascii_case("X") || basis.eq_ignore_ascii_case("Z"))
        {
            match (words.next(), words.next()) {
                (None, _) => return CompletionKind::Rotation,
                (Some(name), None) if name.eq_ignore_ascii_case("sequential") => {
                    return CompletionKind::GrowthDirection;
                }
                (Some(name), None)
                    if name.eq_ignore_ascii_case("balanced")
                        || name.eq_ignore_ascii_case("extended") =>
                {
                    return CompletionKind::GrowthAxis;
                }
                _ => {}
            }
        }
    }
    if let Some(left) = trimmed.strip_suffix(':') {
        return if is_block_statement(trimmed) {
            CompletionKind::Block
        } else if left.split_ascii_whitespace().count() == 1 {
            CompletionKind::Module
        } else {
            CompletionKind::Any
        };
    }
    if ["-H>", "=>"].iter().any(|arrow| trimmed.ends_with(arrow)) {
        return CompletionKind::Reference;
    }
    if trimmed.ends_with("->") {
        return CompletionKind::Direction;
    }
    if last_word_is(trimmed, "feedback")
        || (trimmed.ends_with(',') && first_word_is(trimmed, "feedback"))
    {
        return CompletionKind::Pauli;
    }
    if last_word_is(trimmed, "resolve") {
        return CompletionKind::Branch;
    }
    if last_word_is(trimmed, "if") {
        return CompletionKind::Expression;
    }
    if trimmed.ends_with('=') {
        return if first_word_is(trimmed, "out") {
            CompletionKind::Expression
        } else {
            CompletionKind::Assignment
        };
    }
    if trimmed.ends_with(']') && is_block_statement(trimmed) {
        return CompletionKind::Modifier;
    }
    CompletionKind::Any
}

fn collect_completions(
    kind: CompletionKind,
    prefix: &str,
    current: &str,
    words: &CompletionWords,
    items: &mut Vec<String>,
) {
    // Kinds backed by a Rust enum render their variants first so the popup
    // still leads with them; everything else reduces to a fixed keyword list
    // plus a list harvested from the buffer.
    match kind {
        CompletionKind::Block => {
            for kind in BlockKind::all_kinds() {
                let text = match kind {
                    BlockKind::Walking(_) => "walk ".to_owned(),
                    BlockKind::PatchRotation(_) => "rotate ".to_owned(),
                    _ => kind.to_string(),
                };
                add_completion(items, prefix, current, text);
            }
        }
        CompletionKind::Walk => {
            for kind in WalkingBoundaryKind::ALL {
                add_completion(items, prefix, current, kind.to_string());
            }
        }
        CompletionKind::Direction => {
            for direction in Direction::iter() {
                add_completion(items, prefix, current, direction.to_string());
            }
        }
        CompletionKind::Role => {
            for role in [
                PortRole::Auto,
                PortRole::Input,
                PortRole::Output,
                PortRole::Multiplex,
            ] {
                add_completion(items, prefix, current, role.as_str());
            }
        }
        _ => {}
    }

    let (keywords, harvested): (&[&str], &[String]) = match kind {
        CompletionKind::Any => (
            &[
                "BLOG 1.0",
                "import ",
                "module ",
                "in ",
                "out ",
                "branch ",
                "measure ",
                "resolve ",
                "discard if ",
                "feedback ",
                "if ",
                "false ",
                "true ",
            ],
            &[],
        ),
        CompletionKind::Expression => (&[], &words.expressions),
        CompletionKind::Assignment => (&["measure "], &words.expressions),
        CompletionKind::Module => (&[], &words.modules),
        CompletionKind::Branch => (&[], &words.branches),
        CompletionKind::Reference | CompletionKind::Direction => (&[], &words.references),
        CompletionKind::Basis => (&["X", "Z"], &[]),
        CompletionKind::Rotation => (&["sequential ", "balanced ", "extended "], &[]),
        CompletionKind::GrowthDirection => (&["+X", "-X", "+Y", "-Y"], &[]),
        CompletionKind::GrowthAxis => (&["X", "Y"], &[]),
        CompletionKind::Axis | CompletionKind::Pauli => (&["X", "Y", "Z"], &[]),
        CompletionKind::Modifier => (&["height=", "color=", "role="], &[]),
        CompletionKind::Height => (&["d", "2d", "d/2", "3d/2"], &[]),
        CompletionKind::Block | CompletionKind::Walk | CompletionKind::Role => (&[], &[]),
    };
    for keyword in keywords {
        add_completion(items, prefix, current, *keyword);
    }
    // Harvested lists are already unique. Only compare against fixed choices,
    // not all earlier matches: opening completion must stay linear for large modules.
    let fixed_choices = items.len();
    for word in harvested {
        if starts_with_ascii_case(word.trim_end(), prefix)
            && word != current
            && !items[..fixed_choices].contains(word)
        {
            items.push(word.clone());
        }
    }
}

fn add_completion(items: &mut Vec<String>, prefix: &str, current: &str, text: impl AsRef<str>) {
    let text = text.as_ref();
    if starts_with_ascii_case(text.trim_end(), prefix)
        && text != current
        && !items.iter().any(|item| item == text)
    {
        items.push(text.to_owned());
    }
}

fn byte_index_at_char(text: &str, character: usize) -> Option<usize> {
    text.char_indices()
        .nth(character)
        .map(|(byte, _)| byte)
        .or_else(|| (character == text.chars().count()).then_some(text.len()))
}

fn completion_range(buffer: &str, cursor: usize) -> Range<usize> {
    let start = buffer[..cursor].trim_end_matches(is_completion_char).len();
    let end = buffer[cursor..]
        .find(|character: char| !is_completion_char(character))
        .map_or(buffer.len(), |offset| cursor + offset);
    start..end
}

fn is_completion_char(character: char) -> bool {
    character.is_ascii_alphanumeric() || matches!(character, '_' | '/' | '.' | '+' | '-')
}

fn starts_with_ascii_case(value: &str, prefix: &str) -> bool {
    value
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

fn ends_with_ascii_case(value: &str, suffix: &str) -> bool {
    value
        .get(value.len().saturating_sub(suffix.len())..)
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
}

fn last_word(value: &str) -> &str {
    value
        .trim_end()
        .rsplit(|character: char| !is_completion_char(character))
        .next()
        .unwrap_or_default()
}

fn last_word_is(value: &str, expected: &str) -> bool {
    last_word(value).eq_ignore_ascii_case(expected)
}

fn first_word_is(value: &str, expected: &str) -> bool {
    value
        .split_ascii_whitespace()
        .next()
        .is_some_and(|word| word.eq_ignore_ascii_case(expected))
}

fn is_block_statement(value: &str) -> bool {
    value
        .trim_start()
        .split_once(':')
        .is_some_and(|(id, _)| id.trim().parse::<u64>().is_ok())
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum LineMode {
    #[default]
    Code,
    Quoted,
    Tag,
    Comment,
}

#[derive(Default)]
struct LineScan {
    opens: usize,
    closes: usize,
    mode: LineMode,
}

fn scan_line(line: &str) -> LineScan {
    let mut scan = LineScan::default();
    for character in line.chars() {
        match scan.mode {
            LineMode::Quoted => {
                if character == '"' {
                    scan.mode = LineMode::Code;
                }
            }
            LineMode::Tag => {
                if character == '>' {
                    scan.mode = LineMode::Code;
                }
            }
            LineMode::Comment => break,
            LineMode::Code => match character {
                '"' => scan.mode = LineMode::Quoted,
                '<' => scan.mode = LineMode::Tag,
                '#' => scan.mode = LineMode::Comment,
                '{' => scan.opens += 1,
                '}' => scan.closes += 1,
                _ => {}
            },
        }
    }
    scan
}

/// Reindents a parseable buffer; `None` when it does not parse.
pub fn format_blog(source: &str) -> Option<String> {
    if parse_blog_program_to_ast(source).is_err() && parse_blog_to_ast(source).is_err() {
        return None;
    }
    let mut output = String::with_capacity(source.len() + 1);
    let mut depth = 0usize;
    for line in source.lines() {
        let scan = scan_line(line);
        depth = depth.saturating_sub(scan.closes);
        let line = line.trim();
        if !line.is_empty() {
            for _ in 0..depth {
                output.push_str("  ");
            }
            output.push_str(line);
        }
        output.push('\n');
        depth += scan.opens;
    }
    while output.ends_with("\n\n") {
        output.pop();
    }
    Some(output)
}

/// Apply a completion and return the new character offset, ignoring stale ranges.
pub fn apply_completion(buffer: &mut String, completion: &CompletionSession) -> Option<usize> {
    buffer.get(completion.replace.clone())?;
    let before = buffer[..completion.replace.start].chars().count();
    let insert = completion.items.get(completion.selected)?;
    buffer.replace_range(completion.replace.clone(), insert);
    Some(before + insert.chars().count())
}

/// Insert an indented newline in place of a character selection, returning the new caret.
pub fn insert_indented_newline(buffer: &mut String, selected: Range<usize>) -> Option<usize> {
    if selected.start > selected.end {
        return None;
    }
    let start = byte_index_at_char(buffer, selected.start)?;
    let mut end = byte_index_at_char(buffer, selected.end)?;
    let line_start = line_start_of_byte(buffer, start);
    let before = &buffer[line_start..start];
    let indent = &before[..before.len() - before.trim_start_matches([' ', '\t']).len()];
    let nested = {
        let scan = scan_line(before);
        scan.opens > scan.closes
    };
    // Measure the run of blanks after the caret once, then reuse it to skip
    // them when the closing brace is pulled onto its own line.
    let after = buffer[end..].trim_start_matches([' ', '\t']);
    let closing = nested && after.starts_with('}');
    if closing {
        end = buffer.len() - after.len();
    }

    let mut insertion = format!("\n{indent}");
    if nested {
        insertion.push_str("  ");
    }
    let cursor = selected.start + insertion.chars().count();
    if closing {
        insertion.push('\n');
        insertion.push_str(indent);
    }
    buffer.replace_range(start..end, &insertion);
    Some(cursor)
}

fn lower_body(source: &SourceFile) -> Option<BlockGraph> {
    lower_blog_ast_deferred(source, implicit_inputs(&source.action_stmts)).ok()
}

fn implicit_inputs(actions: &[Spanned<ActionStmt>]) -> HashSet<String> {
    let produced = actions
        .iter()
        .filter_map(|action| match &action.node {
            ActionStmt::Measure(definition) => Some(definition.name.node.clone()),
            ActionStmt::Let(definition) => Some(definition.name.node.clone()),
            _ => None,
        })
        .collect::<HashSet<_>>();
    let mut inputs = HashSet::new();
    for action in actions {
        let expression = match &action.node {
            ActionStmt::Let(definition) => Some(&definition.expr.node),
            ActionStmt::DiscardIf(expression) => Some(&expression.node),
            ActionStmt::Resolve(definition) => Some(&definition.condition.node),
            ActionStmt::Feedback(definition) => definition
                .condition
                .as_ref()
                .map(|expression| &expression.node),
            ActionStmt::Measure(_) => None,
        };
        if let Some(expression) = expression {
            collect_expr_names(expression, &mut inputs);
        }
    }
    inputs.retain(|name| !produced.contains(name));
    inputs
}

fn collect_expr_names(expression: &AstExpr, names: &mut HashSet<String>) {
    match expression {
        AstExpr::Var(name) => {
            names.insert(name.clone());
        }
        AstExpr::Not(inner) => collect_expr_names(&inner.node, names),
        AstExpr::Binary(_, left, right) => {
            collect_expr_names(&left.node, names);
            collect_expr_names(&right.node, names);
        }
    }
}

fn cursor_line_starts(buffer: &str) -> (Vec<(usize, usize)>, usize) {
    let mut starts = vec![(0, 0)];
    let mut character = 0;
    for (byte, value) in buffer.char_indices() {
        character += 1;
        if value == '\n' {
            starts.push((character, byte + value.len_utf8()));
        }
    }
    (starts, character)
}

fn line_start_of_byte(buffer: &str, byte: usize) -> usize {
    let byte = byte.min(buffer.len());
    buffer[..byte].rfind('\n').map_or(0, |index| index + 1)
}

fn index_module_instances(
    buffer: &str,
    source: &ModularSourceFile,
    program: &BlockGraph,
    by_line_start: &mut HashMap<usize, HashSet<GraphElement>>,
) {
    let Ok(flattened) = flatten_module_definition(program, program.root(), "") else {
        return;
    };
    let source_modules = source
        .modules
        .iter()
        .map(|module| (module.node.name.node.as_str(), &module.node))
        .collect::<HashMap<_, _>>();
    let mut stack = vec![(program.root(), String::new())];
    while let Some((module, parent_path)) = stack.pop() {
        let source_module = source_modules[&module.name.as_str()];
        for (instance, statement) in module.instances.iter().zip(&source_module.instance_stmts) {
            let path = qualified_name(&parent_path, &instance.name);
            let owns = |candidate: &str| {
                candidate
                    .strip_prefix(&path)
                    .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with("__"))
            };
            let owns_block = |position| {
                flattened
                    .sites
                    .get(&position)
                    .is_some_and(|site| owns(&site.instance_path))
            };
            let elements = by_line_start
                .entry(line_start_of_byte(buffer, statement.span.start as usize))
                .or_default();
            elements.extend(GraphElement::all_in(&flattened.graph).filter(
                |element| match *element {
                    GraphElement::Block(position) => owns_block(position),
                    GraphElement::Pipe(source, target) => {
                        [source, target].into_iter().all(|endpoint| {
                            flattened
                                .graph
                                .get_endpoint_block(endpoint)
                                .is_some_and(|block| owns_block(block.pos()))
                        })
                    }
                },
            ));
            elements.extend(
                flattened
                    .graph
                    .branch_definitions()
                    .iter()
                    .filter(|region| owns_block(region.target))
                    .flat_map(branch_elements),
            );
            stack.push((
                program
                    .module(&instance.definition)
                    .expect("validated instance names a module"),
                path,
            ));
        }
    }
}

fn index_module(
    buffer: &str,
    module: &ModuleDef,
    graph: &BlockGraph,
    direct_pipes: &[(IVec3, IVec3)],
    by_line_start: &mut HashMap<usize, HashSet<GraphElement>>,
) {
    index_body(
        buffer,
        &module.data_stmts,
        &module.action_stmts,
        graph,
        by_line_start,
    );
    let ids = common_block_id_map(&module.data_stmts, graph);
    for stmt in &module.interface_stmts {
        if let InterfaceStmt::Quantum(port) = &stmt.node
            && let Some(block) = ids.get(&port.block_id.node)
        {
            by_line_start
                .entry(line_start_of_byte(buffer, stmt.span.start as usize))
                .or_default()
                .insert(GraphElement::Block(block.pos()));
        }
    }
    let mut direct_pipes = direct_pipes.iter().copied();
    for stmt in &module.connect_stmts {
        let elements = match &stmt.node {
            ConnectStmt::Bind { source, target, .. } => [source, target]
                .into_iter()
                .filter_map(|endpoint| match &endpoint.node {
                    ConnectEndpointAst::Block(id) => ids.get(id).map(Block::pos),
                    ConnectEndpointAst::Name(_) => None,
                })
                .map(GraphElement::Block)
                .collect(),
            ConnectStmt::Pipe { .. } => direct_pipes
                .next()
                .map(|(src, dst)| HashSet::from([GraphElement::Pipe(src, dst).canonical()]))
                .unwrap_or_default(),
        };
        by_line_start
            .entry(line_start_of_byte(buffer, stmt.span.start as usize))
            .or_default()
            .extend(elements);
    }
}

fn index_body(
    buffer: &str,
    data_stmts: &[Spanned<DataStmt>],
    action_stmts: &[Spanned<ActionStmt>],
    graph: &BlockGraph,
    by_line_start: &mut HashMap<usize, HashSet<GraphElement>>,
) {
    let common = common_block_id_map(data_stmts, graph);
    let regions = graph
        .branch_regions()
        .unwrap_or_default()
        .into_iter()
        .map(|region| (region.name.clone(), region))
        .collect::<HashMap<_, _>>();
    let branch_map = regions
        .iter()
        .map(|(name, region)| (name.clone(), branch_elements(region)))
        .collect::<HashMap<_, _>>();
    let common_scope = BlockScope::common(&common);
    for stmt in data_stmts {
        let elements = match &stmt.node {
            DataStmt::Block(block) => HashSet::from([GraphElement::Block(block.pos.node)]),
            DataStmt::Pipe(pipe) => pipe_element(pipe, &common_scope, graph.pipes())
                .into_iter()
                .collect(),
            DataStmt::Branch(branch) => branch_map
                .get(&branch.name.node)
                .cloned()
                .unwrap_or_default(),
        };
        by_line_start
            .entry(line_start_of_byte(buffer, stmt.span.start as usize))
            .or_default()
            .extend(elements);
        if let DataStmt::Branch(branch) = &stmt.node {
            let Some(region) = regions.get(&branch.name.node) else {
                continue;
            };
            for (arm, resolved) in [
                (&branch.on_false, region.on_false()),
                (&branch.on_true, region.on_true()),
            ] {
                let local = arm_block_id_map(arm, resolved);
                let scope = BlockScope {
                    common: &common,
                    local: Some(&local),
                };
                for arm_stmt in arm {
                    let element = match &arm_stmt.node {
                        BranchArmStmt::Block(block) => Some(GraphElement::Block(block.pos.node)),
                        BranchArmStmt::Pipe(pipe) => pipe_element(pipe, &scope, resolved.pipes()),
                    };
                    by_line_start
                        .entry(line_start_of_byte(buffer, arm_stmt.span.start as usize))
                        .or_default()
                        .extend(element);
                }
            }
        }
    }
    for stmt in action_stmts {
        by_line_start
            .entry(line_start_of_byte(buffer, stmt.span.start as usize))
            .or_default()
            .extend(action_stmt_elements(
                stmt,
                &common_scope,
                &branch_map,
                graph,
            ));
    }
}

fn common_block_id_map(
    data_stmts: &[Spanned<DataStmt>],
    graph: &BlockGraph,
) -> HashMap<u32, Block> {
    data_stmts
        .iter()
        .filter_map(|stmt| match &stmt.node {
            DataStmt::Block(block) => graph
                .get_block(block.pos.node)
                .cloned()
                .map(|resolved| (block.id.node, resolved)),
            DataStmt::Pipe(_) | DataStmt::Branch(_) => None,
        })
        .collect()
}

fn arm_block_id_map(arm: &[Spanned<BranchArmStmt>], resolved: &BranchArm) -> HashMap<u32, Block> {
    arm.iter()
        .filter_map(|stmt| {
            let BranchArmStmt::Block(block) = &stmt.node else {
                return None;
            };
            resolved
                .blocks()
                .find(|candidate| candidate.pos() == block.pos.node)
                .cloned()
                .map(|candidate| (block.id.node, candidate))
        })
        .collect()
}

fn branch_elements(region: &BranchRegion) -> HashSet<GraphElement> {
    [false, true]
        .into_iter()
        .flat_map(|value| {
            let arm = region.arm(value);
            arm.blocks()
                .map(|block| GraphElement::Block(block.pos()))
                .chain(
                    arm.pipes()
                        .map(|pipe| GraphElement::Pipe(pipe.src(), pipe.dst()).canonical()),
                )
                .chain(
                    region
                        .arm_incoming(value)
                        .iter()
                        .map(|cut| GraphElement::Pipe(cut.pipe.src(), cut.pipe.dst()).canonical()),
                )
        })
        .collect()
}

struct BlockScope<'a> {
    common: &'a HashMap<u32, Block>,
    local: Option<&'a HashMap<u32, Block>>,
}

impl<'a> BlockScope<'a> {
    fn common(common: &'a HashMap<u32, Block>) -> Self {
        Self {
            common,
            local: None,
        }
    }

    fn get(&self, id: u32) -> Option<&Block> {
        self.local
            .and_then(|local| local.get(&id))
            .or_else(|| self.common.get(&id))
    }
}

fn pipe_element<'a>(
    def: &PipeDef,
    blocks: &BlockScope<'_>,
    pipes: impl Iterator<Item = &'a Pipe>,
) -> Option<GraphElement> {
    let directional = match &def.dst.node {
        PipeDst::Dir(direction) => {
            let src = resolve_pipe_src(&def.src.node, *direction, blocks)?;
            Some((src, checked_add_position(src, direction.to_ivec3()).ok()?))
        }
        PipeDst::Ref(_) => None,
    };
    let mut matches = pipes.filter(|pipe| match &def.dst.node {
        PipeDst::Dir(_) => directional == Some((pipe.src(), pipe.dst())),
        PipeDst::Ref(dst) => {
            ref_matches(&def.src.node, pipe.src(), blocks) && ref_matches(dst, pipe.dst(), blocks)
        }
    });
    let pipe = matches.next()?;
    matches
        .next()
        .is_none()
        .then(|| GraphElement::Pipe(pipe.src(), pipe.dst()).canonical())
}

fn action_stmt_elements(
    stmt: &Spanned<ActionStmt>,
    blocks: &BlockScope<'_>,
    branch_map: &HashMap<String, HashSet<GraphElement>>,
    graph: &BlockGraph,
) -> HashSet<GraphElement> {
    match &stmt.node {
        ActionStmt::Measure(measure) => match &measure.target.node {
            MeasureTargetAst::Node(target) => resolve_ref(target, blocks)
                .map(GraphElement::Block)
                .into_iter()
                .collect(),
            MeasureTargetAst::Edge(target, dir) => pipe_from_ref(target, *dir, blocks, graph)
                .into_iter()
                .collect(),
        },
        ActionStmt::Resolve(resolve) => match &resolve.target.node {
            ResolveTargetDef::Ref(target) => resolve_ref(target, blocks)
                .map(GraphElement::Block)
                .into_iter()
                .collect(),
            ResolveTargetDef::Branch(name) => branch_map.get(name).cloned().unwrap_or_default(),
        },
        ActionStmt::Feedback(feedback) => feedback
            .targets
            .iter()
            .filter_map(|target| match &target.direction {
                Some(dir) => pipe_from_ref(&target.target.node, dir.node, blocks, graph),
                None => resolve_ref(&target.target.node, blocks).map(GraphElement::Block),
            })
            .collect(),
        ActionStmt::Let(_) | ActionStmt::DiscardIf(_) => HashSet::new(),
    }
}

fn pipe_from_ref(
    target: &Ref,
    dir: Direction,
    blocks: &BlockScope<'_>,
    graph: &BlockGraph,
) -> Option<GraphElement> {
    let src = resolve_pipe_src(target, dir, blocks)?;
    let dst = checked_add_position(src, dir.to_ivec3()).ok()?;
    graph
        .get_pipe(src, dst)
        .map(|_| GraphElement::Pipe(src, dst).canonical())
}

fn resolve_pipe_src(target: &Ref, dir: Direction, blocks: &BlockScope<'_>) -> Option<IVec3> {
    match target {
        Ref::Pos(position) => Some(*position),
        Ref::Id(id) => blocks
            .get(*id)
            .map(|block| block.endpoint_for_direction(dir)),
    }
}

fn ref_matches(target: &Ref, endpoint: IVec3, blocks: &BlockScope<'_>) -> bool {
    match target {
        Ref::Pos(position) => *position == endpoint,
        Ref::Id(id) => blocks.get(*id).is_some_and(|block| {
            block
                .connectable_offsets()
                .into_iter()
                .any(|offset| block.pos() + offset == endpoint)
        }),
    }
}

fn resolve_ref(target: &Ref, blocks: &BlockScope<'_>) -> Option<IVec3> {
    match target {
        Ref::Pos(pos) => Some(*pos),
        Ref::Id(id) => blocks.get(*id).map(Block::pos),
    }
}

#[cfg(test)]
fn elements_at_blog_cursor(buffer: &str, cursor_char_index: usize) -> HashSet<GraphElement> {
    let mut language = BlogLanguageState::default();
    language.refresh(buffer, 1);
    let Some(line_start) = language.index.line_start_at_char(cursor_char_index) else {
        return HashSet::new();
    };
    language
        .index
        .elements_at_line(line_start)
        .cloned()
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::ivec3;

    fn cursor_on_line(buffer: &str, needle: &str) -> usize {
        buffer[..buffer.find(needle).expect("needle exists")]
            .chars()
            .count()
    }

    #[test]
    fn cursor_line_index_handles_unicode_and_end() {
        let blog = "BLOG 1.0\nmodule main {\n# α\n#\n}\n";
        let mut language = BlogLanguageState::default();
        language.refresh(blog, 1);
        let index = language.index;
        let alpha_line = blog.find("# α").unwrap();
        let alpha_cursor = blog[..alpha_line].chars().count();
        assert_eq!(index.line_start_at_char(alpha_cursor + 2), Some(alpha_line));
        assert_eq!(index.line_start_at_char(blog.chars().count() + 1), None);
    }

    #[test]
    fn graph_body_language_matches_application_and_preserves_source_lines() {
        let source = "BLOG 1.0\n0: ZXZ [0,0,0]\n1: ZXZ [0,0,1]\n0 -> +Z\n2: XZX [3,0,0]\n3: XZX [3,0,1]\n2 -> +Z\n";
        assert_eq!(BlockGraph::from_text(source).unwrap().block_count(), 4);
        let mut language = BlogLanguageState::default();
        language.refresh(source, 1);
        assert!(language.diagnostic.is_none());
        let line = source.find("2: XZX").unwrap();
        assert!(
            language
                .index
                .elements_at_line(line)
                .unwrap()
                .contains(&GraphElement::Block(IVec3::new(3, 0, 0)))
        );
        let pipe = source.find("2 ->").unwrap();
        assert!(
            language
                .index
                .elements_at_line(pipe)
                .unwrap()
                .contains(&GraphElement::Pipe(
                    IVec3::new(3, 0, 0),
                    IVec3::new(3, 0, 1)
                ))
        );
        assert_eq!(format_blog(source).as_deref(), Some(source));
        language.refresh("BLOG 1.0\n0: ZXZ [0,0,0]\n1: XZX [0,0,0]\n", 2);
        assert!(language.diagnostic.is_some());
        language.refresh("BLOG 1.0\n0: ZXZ [0,0,\n", 3);
        assert!(language.diagnostic.as_ref().unwrap().span.unwrap().start > 9);
        language.refresh(source, 4);
        assert!(language.diagnostic.is_none());
        language.refresh("BLOG 1.0\n", 5);
        assert!(language.diagnostic.is_none());
    }

    #[test]
    fn language_analysis_is_cached_and_reports_parse_and_lower_errors() {
        let mut language = BlogLanguageState::default();
        let valid = "BLOG 1.0\n\nmodule main {\n}\n";
        assert!(language.refresh(valid, 1));
        assert!(!language.refresh(valid, 1));
        assert!(language.diagnostic.is_none());

        let invalid = "BLOG 1.0\n\nmodule main {\n  0: ZXZ [0, 0,\n}\n";
        assert!(language.refresh(invalid, 2));
        assert!(language.diagnostic.as_ref().unwrap().span.is_some());
        assert!(language.words.modules.iter().any(|word| word == "main"));

        let overlap = "BLOG 1.0\n\nmodule main {\n  0: ZXZ [0, 0, 0]\n  1: ZXZ [0, 0, 0]\n}\n";
        assert!(language.refresh(overlap, 3));
        assert!(language.diagnostic.is_some());
    }

    #[test]
    fn formatter_indents_without_rewriting_comments_or_tags() {
        let source = "BLOG 1.0  \n\nmodule main {   \n0: ZXZ [0, 0, 0] # } ignored  \nbranch b {\nfalse {\n1: X [0, 0, 1] <tag{keep}>\n}\ntrue {\n2: Z [0, 0, 1]\n}\n}\n}\n\n";
        let expected = "BLOG 1.0\n\nmodule main {\n  0: ZXZ [0, 0, 0] # } ignored\n  branch b {\n    false {\n      1: X [0, 0, 1] <tag{keep}>\n    }\n    true {\n      2: Z [0, 0, 1]\n    }\n  }\n}\n";

        let formatted = format_blog(source).unwrap();
        assert_eq!(formatted, expected);
        assert_eq!(format_blog(&formatted).unwrap(), formatted);
    }

    #[test]
    fn newline_keeps_indent_and_splits_braces() {
        let mut block = "module main {}".to_owned();
        let cursor = "module main {".chars().count();
        let cursor = insert_indented_newline(&mut block, cursor..cursor).unwrap();
        assert_eq!(block, "module main {\n  \n}");
        assert_eq!(cursor, "module main {\n  ".chars().count());

        let mut statement = "  0: ZXZ [0, 0, 0]".to_owned();
        let cursor = statement.chars().count();
        insert_indented_newline(&mut statement, cursor..cursor).unwrap();
        assert_eq!(statement, "  0: ZXZ [0, 0, 0]\n  ");
    }

    #[test]
    fn completion_uses_context_and_module_members() {
        let partial = "BLOG 1.0\n\nmodule main {\n  0: ZX";
        let mut language = BlogLanguageState::default();
        language.refresh(partial, 1);
        language.update_cursor(Some(partial.chars().count()));
        assert!(language.completion.is_none());
        language.trigger_completion(partial, 1);
        let block_kinds = language.completion.as_ref().unwrap();
        assert!(block_kinds.items.iter().any(|item| item == "ZXZ"));

        let valid = "BLOG 1.0\n\nmodule Child {\n  in q: data = 0\n  out ready = flag\n  0: Port [0, 0, 0] role=input <q>\n}\n\nmodule main {\n  child: Child @ [0, 0, 0]\n}\n";
        let source = parse_blog_program_to_ast(valid).unwrap();
        let words = completion_words(&source);
        assert!(
            [
                &words.modules,
                &words.branches,
                &words.expressions,
                &words.references,
            ]
            .into_iter()
            .flatten()
            .all(|word| word.parse::<u64>().is_err())
        );
        let editing = format!("{}  child.\n}}\n", valid.strip_suffix("}\n").unwrap());
        let cursor = editing[..editing.find("child.\n").unwrap() + "child.".len()]
            .chars()
            .count();
        let mut members = completion_at(&editing, cursor, &words).unwrap();
        assert_eq!(
            members
                .items
                .iter()
                .map(String::as_str)
                .collect::<HashSet<_>>(),
            HashSet::from(["child.q", "child.ready"])
        );
        members.cycle(-1);
        assert_eq!(members.selected, members.items.len() - 1);
        members.cycle(1);
        assert_eq!(members.selected, 0);

        let complete = |line: &str| completion_at(line, line.chars().count(), &words);
        assert!(complete("  in q: ").is_none());
        assert!(complete("  0: ZXZ [0, ").is_none());
        assert!(complete("  child: Child @ [0, 0, 0]").is_none());
        assert!(
            complete("  0: ZXZ [0, 0, 0]")
                .unwrap()
                .items
                .iter()
                .any(|item| item == "height=")
        );
        let feedback = complete("  feedback X 0, ").unwrap();
        assert_eq!(feedback.items, ["X", "Y", "Z"]);
        let rotation = complete("  child: Child @ [0, 0, 0] rotate ").unwrap();
        assert_eq!(rotation.items, ["X", "Y", "Z"]);
        assert_eq!(complete("  0: rotate X b").unwrap().items, ["balanced "]);
        assert_eq!(
            complete("  0: rotate X sequential -").unwrap().items,
            ["-X", "-Y"]
        );
        assert_eq!(
            complete("  0: rotate Z extended ").unwrap().items,
            ["X", "Y"]
        );
        let bit_target = complete("  enabled => ").unwrap();
        assert!(!bit_target.items.iter().any(|item| item == "+X"));
    }

    #[test]
    fn hover_uses_resolved_extended_block_endpoints() {
        let blog = "\
BLOG 1.0

module main {
  0: walk XZZ [0, 0, 0] -> [1, 1, 1]
  1: ZXZ [2, 1, 1]
  0 -> +X
  m = measure 0 -> +X
}
";
        let expected =
            HashSet::from([GraphElement::Pipe(ivec3(1, 1, 1), ivec3(2, 1, 1)).canonical()]);

        assert_eq!(
            elements_at_blog_cursor(blog, cursor_on_line(blog, "0 -> +X")),
            expected
        );
        assert_eq!(
            elements_at_blog_cursor(blog, cursor_on_line(blog, "measure")),
            expected
        );
        let gradual = "BLOG 1.0\n0: rotate Z sequential +X [0,0,0]\n1: Port [0,0,2]\n0 -> +Z\n";
        assert_eq!(
            elements_at_blog_cursor(gradual, cursor_on_line(gradual, "0 -> +Z")),
            HashSet::from([GraphElement::Pipe(ivec3(0, 0, 1), ivec3(0, 0, 2)).canonical()])
        );
    }

    #[test]
    fn branch_hover_does_not_resolve_sibling_ids() {
        let blog = "BLOG 1.0\n\nmodule main {\n0: ZXZ [0,0,0]\nbranch b {\n  false {\n    1: ZXZ [0,0,1]\n    0 -> 1\n  }\n  true {\n    2: ZXZ [0,0,1]\n    0 -> 1 # sibling\n  }\n}\n}\n";

        assert!(elements_at_blog_cursor(blog, cursor_on_line(blog, "0 -> 1 # sibling")).is_empty());
    }

    #[test]
    fn modular_hover_uses_each_definition_id_scope() {
        let blog =
            "BLOG 1.0\n\nmodule A {\n  0: ZXZ [1,0,0]\n}\n\nmodule main {\n  0: ZXZ [2,0,0]\n}\n";

        assert_eq!(
            elements_at_blog_cursor(blog, cursor_on_line(blog, "0: ZXZ [1")),
            HashSet::from([GraphElement::Block(ivec3(1, 0, 0))])
        );
        assert_eq!(
            elements_at_blog_cursor(blog, cursor_on_line(blog, "0: ZXZ [2")),
            HashSet::from([GraphElement::Block(ivec3(2, 0, 0))])
        );
    }

    #[test]
    fn module_instance_statement_maps_to_whole_instance() {
        let blog = "BLOG 1.0\n\nmodule Stage {\n  0: ZXZ [0,0,0]\n  1: XZZ [1,0,0]\n  0 -> +X\n}\n\nmodule main {\n  stage: Stage @ [2,0,0] rotate Z 90\n}\n";

        assert_eq!(
            elements_at_blog_cursor(blog, cursor_on_line(blog, "stage:")),
            HashSet::from([
                GraphElement::Block(ivec3(2, 0, 0)),
                GraphElement::Block(ivec3(2, 1, 0)),
                GraphElement::Pipe(ivec3(2, 0, 0), ivec3(2, 1, 0)).canonical(),
            ])
        );
    }

    #[test]
    fn modular_direct_pipe_maps_to_composed_endpoints() {
        let blog = "BLOG 1.0\n\nmodule Stage {\n  in q_in: data = 0\n  out q_out: data = 1\n  0: Port [0,0,0] role=input <q_in>\n  1: Port [0,0,2] role=output <q_out>\n  2: ZXZ [0,0,1]\n  0 -> +Z\n  2 -> +Z\n}\n\nmodule main {\n  in q_in: data = 100\n  out q_out: data = 101\n  lower: Stage @ [0,0,0]\n  upper: Stage @ [0,0,1]\n  100: Port [0,0,0] role=input <q_in>\n  101: Port [0,0,3] role=output <q_out>\n  100 -> lower.q_in\n  lower.q_out -> upper.q_in\n  upper.q_out -> 101\n}\n";

        assert_eq!(
            elements_at_blog_cursor(blog, cursor_on_line(blog, "lower.q_out ->")),
            HashSet::from([GraphElement::Pipe(ivec3(0, 0, 1), ivec3(0, 0, 2)).canonical()])
        );
    }

    #[test]
    fn overflowing_pipe_has_no_hover_element() {
        let blog = "BLOG 1.0\n\nmodule main {\n0: ZXZ [2147483647, 0, 0]\n0 -> +X\n}\n";

        assert!(elements_at_blog_cursor(blog, cursor_on_line(blog, "0 ->")).is_empty());
    }

    #[test]
    fn feedback_highlights_blocks_and_directed_pipes_by_id_or_endpoint() {
        for target in ["1", "[1,1,0]"] {
            let blog = format!(
                "BLOG 1.0\nmodule main {{\n0: Port [-1,0,0] role=input\n\
                 1: rotate Z [0,0,0] -> [1,1,0]\n2: Port [2,1,0] role=output\n\
                 0 -> 1\n1 -> 2\nfeedback X 0, Z 2, X {target} -> +X if m\n}}"
            );
            assert_eq!(
                elements_at_blog_cursor(&blog, cursor_on_line(&blog, "feedback")),
                HashSet::from([
                    GraphElement::Block(ivec3(-1, 0, 0)),
                    GraphElement::Block(ivec3(2, 1, 0)),
                    GraphElement::Pipe(ivec3(1, 1, 0), ivec3(2, 1, 0)).canonical(),
                ])
            );
        }
    }

    #[test]
    fn named_resolve_maps_to_its_whole_branch_region() {
        let blog = "\
BLOG 1.0

module main {
  0: ZXZ [0, 0, 0]
  branch b0 {
    false {
      1: X [0, 0, 1]
    }
    true {
      2: ZXZ [0, 0, 1]
      3: ZXZ [0, 0, 2]
      [0, 0, 1] -> +Z
    }
  }
  [0, 0, 0] -> +Z

  resolve b0 if m
}
";

        let elements = elements_at_blog_cursor(blog, cursor_on_line(blog, "resolve"));

        assert_eq!(
            elements,
            HashSet::from([
                GraphElement::Block(ivec3(0, 0, 1)),
                GraphElement::Block(ivec3(0, 0, 2)),
                GraphElement::Pipe(ivec3(0, 0, 0), ivec3(0, 0, 1)).canonical(),
                GraphElement::Pipe(ivec3(0, 0, 1), ivec3(0, 0, 2)).canonical(),
            ])
        );
    }
}
