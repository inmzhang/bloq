//! Live BLOG analysis and lossless transport for both editor frontends.

mod language;
mod transport;
pub use language::{
    BlogDiagnostic, BlogLanguageState, CompletionSession, apply_completion, format_blog,
    insert_indented_newline,
};
pub use transport::{decode, encode};

use bloq_graph::BlockGraph;
use eyre::WrapErr;

/// The authored program and its display projection.
#[derive(Debug)]
pub struct ParsedBlog {
    /// Materialized, face-repaired geometry.
    pub graph: BlockGraph,
    /// Authored graph, including module definitions and actions.
    pub source_graph: BlockGraph,
}

/// Outcome of comparing a successfully parsed draft to its baseline.
#[derive(Debug)]
pub enum LiveBlogResult {
    /// New geometry or authored program.
    Changed(Box<ParsedBlog>),
    /// Only text formatting or comments changed.
    Unchanged,
}

/// Analysis remains useful even if the draft is incomplete.
#[derive(Debug)]
pub struct LiveBlogAnalysis {
    /// Revision-specific language information.
    pub language: BlogLanguageState,
    /// Application result or a diagnostic for the draft.
    pub result: Result<LiveBlogResult, String>,
}

/// Analyze an import or draft without comparing it to a previous revision.
pub fn analyze_live_blog(source: &str, revision: u64) -> LiveBlogAnalysis {
    analyze_live_blog_against(source, revision, None)
}

/// Analyze a draft against its synchronized text, retaining comment-only edits.
pub fn analyze_live_blog_against(
    source: &str,
    revision: u64,
    baseline: Option<&str>,
) -> LiveBlogAnalysis {
    let mut language = BlogLanguageState::default();
    language.refresh(source, revision);
    let result = parse_blog_for_editor(source).map_err(|error| format!("{error:#}"));
    let unchanged = result.as_ref().ok().is_some_and(|parsed| {
        if baseline == Some(source) {
            return true;
        }
        baseline
            .and_then(|source| BlockGraph::from_text(source).ok())
            .is_some_and(|previous| previous.to_blog_text() == parsed.source_graph.to_blog_text())
    });
    LiveBlogAnalysis {
        language,
        result: result.map(|parsed| {
            if unchanged {
                LiveBlogResult::Unchanged
            } else {
                LiveBlogResult::Changed(Box::new(parsed))
            }
        }),
    }
}

/// Parse BLOG, materialize the module hierarchy and repair shadowed faces.
///
/// # Errors
///
/// Returns the parser or materialization diagnostic for invalid input.
pub fn parse_blog_for_editor(source: &str) -> eyre::Result<ParsedBlog> {
    let source_graph = BlockGraph::from_text(source).wrap_err("parse BLOG text")?;
    let graph = source_graph
        .flatten()
        .wrap_err("materialize BLOG modules")?
        .fix_shadowed_faces();
    Ok(ParsedBlog {
        graph,
        source_graph,
    })
}
