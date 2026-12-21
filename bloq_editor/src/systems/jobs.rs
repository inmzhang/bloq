//! Background jobs (validation, stabilizers, `.blog` parsing, compilation) and
//! the system that polls their results.
//!
//! Native builds run each job on the async task pool and route its result to
//! the tab that requested it, discarding results whose graph revision or BLOG
//! source buffer has since moved on; WASM keeps browser file selection async.

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};

use crate::components::EditorCamera;
use crate::program_view::build_concurrent_layer_views;
use crate::resources::{
    BloqViewerState, CompiledBloqView, ConcurrentOpsInputs, DetsliceData, EditorState, EditorTab,
    EditorTabId, EditorTabs, GraphState, LayerCircuitView, Notifications, SliceVisibility,
};
use crate::systems::EditorUpdateSet;
use crate::systems::camera::apply_camera_setting;
use crate::systems::ui::zx_viewer::ZxViewKey;
use crate::systems::ui::{UiIntent, UiIntentBuffer};
use bevy::prelude::*;
use bevy::tasks::futures_lite::future;
use bevy::tasks::{AsyncComputeTaskPool, Task};
#[cfg(not(target_arch = "wasm32"))]
use bloq_compile::CompileStage;
use bloq_compile::{CompileConfig, MAX_CODE_DISTANCE};
use bloq_editor_worker::zx::SimplifiedZxView;
#[cfg(not(target_arch = "wasm32"))]
use bloq_editor_worker::zx::simplified_zx_graph_with_cancellation;
#[cfg(not(target_arch = "wasm32"))]
use bloq_graph::CancellationToken;
use bloq_graph::{BlockGraph, BlockGraphError, ComputationCancelled, StabilizerGenerator};
use color_eyre::eyre::{self, WrapErr};
use strum::Display;
use web_time::Instant;

mod compilation;
#[cfg(test)]
use bloq_editor_worker::blog::analyze_live_blog;
use bloq_editor_worker::blog::{LiveBlogAnalysis, LiveBlogResult, ParsedBlog};
#[cfg(any(not(target_arch = "wasm32"), test))]
use bloq_editor_worker::blog::{analyze_live_blog_against, parse_blog_for_editor};
#[cfg(target_arch = "wasm32")]
mod web_compilation;

#[cfg(test)]
pub(crate) use compilation::compile_graph_for_viewer;
use compilation::{CompiledDownload, build_detslice};

/// Background jobs and their result polling.
pub(crate) struct JobsPlugin;

impl Plugin for JobsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<EditorJobs>().add_systems(
            Update,
            (
                sync_compile_readiness_system,
                poll_editor_jobs_system.run_if(|jobs: Res<EditorJobs>| jobs.is_busy()),
            )
                .chain()
                .in_set(EditorUpdateSet::Jobs),
        );
    }
}

/// The at-most-one in-flight task per job kind. Used both to prevent
/// double-scheduling and to drive the UI's "busy" indicators.
#[derive(Resource, Default)]
pub(crate) struct EditorJobs {
    validation: Option<Task<ValidationJobResult>>,
    stabilizers: Option<Task<StabilizersJobResult>>,
    import_blog_file: Option<Task<ImportBlogFileJobResult>>,
    #[cfg(not(target_arch = "wasm32"))]
    parse_blog: Option<Task<ParseBlogJobResult>>,
    #[cfg(target_arch = "wasm32")]
    parse_blog: Option<ParseBlogRequest>,
    #[cfg(not(target_arch = "wasm32"))]
    live_blog: Option<Task<LiveBlogJobResult>>,
    #[cfg(target_arch = "wasm32")]
    live_blog: Option<LiveBlogRequest>,
    #[cfg(not(target_arch = "wasm32"))]
    compile: Option<Task<CompileJobResult>>,
    #[cfg(not(target_arch = "wasm32"))]
    viewer_compile: Option<Task<ViewerCompileJobResult>>,
    #[cfg(not(target_arch = "wasm32"))]
    progress: Option<CompileProgress>,
    #[cfg(target_arch = "wasm32")]
    web_compile: Option<WebCompileJob>,
    concurrent_ops: Option<Task<ConcurrentOpsJobResult>>,
    detslice: Option<Task<DetsliceJobResult>>,
    #[cfg(not(target_arch = "wasm32"))]
    zx_simplification: Option<Task<ZxSimplificationResult>>,
    #[cfg(target_arch = "wasm32")]
    web_zx_simplification: Option<(EditorTabId, ZxViewKey)>,
    #[cfg(not(target_arch = "wasm32"))]
    zx_request: Option<(EditorTabId, ZxViewKey, CancellationToken)>,
}

impl EditorJobs {
    /// Whether any background job is running.
    pub(crate) fn is_busy(&self) -> bool {
        self.validation.is_some()
            || self.stabilizers.is_some()
            || self.import_blog_file.is_some()
            || self.parse_blog.is_some()
            || self.live_blog.is_some()
            || self.compilation_running()
            || self.concurrent_ops.is_some()
            || self.detslice.is_some()
            || self.zx_simplification_running()
    }

    /// Whether a validation job is running.
    pub(crate) fn validation_running(&self) -> bool {
        self.validation.is_some()
    }

    /// Whether a stabilizer job is running.
    pub(crate) fn stabilizers_running(&self) -> bool {
        self.stabilizers.is_some()
    }

    /// Whether a download or viewer compile is running.
    pub(crate) fn compilation_running(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.compile.is_some() || self.viewer_compile.is_some()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.web_compile.is_some()
        }
    }

    pub(crate) fn compilation_owner(&self) -> Option<(EditorTabId, u64, bool)> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.progress
                .as_ref()
                .filter(|_| self.compilation_running())
                .map(|progress| {
                    (
                        progress.tab_id,
                        progress.revision,
                        self.viewer_compile.is_some(),
                    )
                })
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.web_compile
                .as_ref()
                .map(|job| (job.tab_id, job.revision, job.viewer))
        }
    }

    fn cancel_compilation(&mut self, tab_id: EditorTabId) -> bool {
        if self
            .compilation_owner()
            .is_none_or(|(owner, _, _)| owner != tab_id)
        {
            return false;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(progress) = self.progress.take() {
            progress.cancellation.cancel();
            self.compile = None;
            self.viewer_compile = None;
        }
        #[cfg(target_arch = "wasm32")]
        {
            web_compilation::cancel();
            self.web_compile = None;
        }
        true
    }

    pub(crate) fn zx_simplification_for(&self, tab_id: EditorTabId, key: ZxViewKey) -> bool {
        self.zx_owner() == Some((tab_id, key)) && self.zx_simplification_running()
    }

    fn zx_owner(&self) -> Option<(EditorTabId, ZxViewKey)> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.zx_request.as_ref().map(|(tab, key, _)| (*tab, *key))
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.web_zx_simplification
        }
    }

    pub(crate) fn cancel_zx_simplification(&mut self, tab_id: EditorTabId, key: ZxViewKey) -> bool {
        if self.zx_owner() != Some((tab_id, key)) {
            return false;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((_, _, token)) = self.zx_request.take() {
            token.cancel();
            self.zx_simplification = None;
        }
        #[cfg(target_arch = "wasm32")]
        {
            web_compilation::cancel_zx_simplification();
            self.web_zx_simplification = None;
        }
        true
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn poll_compilation(&mut self) -> (Option<CompileJobResult>, Option<ViewerCompileJobResult>) {
        let download = poll_task(&mut self.compile);
        let viewer = poll_task(&mut self.viewer_compile);
        if download.is_some() || viewer.is_some() {
            self.progress = None;
        }
        (download, viewer)
    }

    #[cfg(target_arch = "wasm32")]
    fn poll_compilation(&mut self) -> (Option<CompileJobResult>, Option<ViewerCompileJobResult>) {
        let Some(pending) = self.web_compile.as_mut() else {
            return (None, None);
        };
        let Some(result) = pending.result.take() else {
            // Let the download/view-building stage paint before doing its work.
            pending.result = web_compilation::poll();
            return (None, None);
        };
        let job = self.web_compile.take().expect("completed browser compile");
        let result = result.map_err(eyre::Report::msg);
        if job.viewer {
            let viewer = ViewerCompileJobResult {
                tab_id: job.tab_id,
                revision: job.revision,
                result: result.and_then(|result| {
                    let config = compilation::config_from_request(&job.request)?;
                    compilation::build_view_from_artifacts(
                        &job.source,
                        &job.request,
                        result.bloq,
                        config,
                        result.compile_duration,
                        result.warnings,
                    )
                }),
            };
            (None, Some(viewer))
        } else {
            let download = CompileJobResult {
                tab_id: job.tab_id,
                revision: job.revision,
                result: result.and_then(|result| {
                    compilation::export_download(result.bloq, &job.request, result.warnings)
                }),
            };
            (Some(download), None)
        }
    }

    fn zx_simplification_running(&self) -> bool {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.zx_simplification.is_some()
        }
        #[cfg(target_arch = "wasm32")]
        {
            self.web_zx_simplification.is_some()
        }
    }

    pub(crate) fn compilation_progress(
        &self,
        tab_id: EditorTabId,
        revision: u64,
    ) -> Option<(String, u64)> {
        #[cfg(target_arch = "wasm32")]
        if let Some(job) = self
            .web_compile
            .as_ref()
            .filter(|job| job.tab_id == tab_id && job.revision == revision)
        {
            let stage = match &job.result {
                Some(Ok(_)) if job.viewer => "Building view".to_string(),
                Some(Ok(_)) => "Exporting output".to_string(),
                Some(Err(_)) => "Compilation failed".to_string(),
                None => web_compilation::stage().unwrap_or_else(|| "Starting compiler".to_string()),
            };
            return Some((stage, job.started.elapsed().as_secs()));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.progress.as_ref().and_then(|progress| {
                (self.compilation_running()
                    && progress.tab_id == tab_id
                    && progress.revision == revision)
                    .then(|| (progress.label(), progress.started.elapsed().as_secs()))
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }

    pub(crate) fn parse_blog_running(&self) -> bool {
        self.import_blog_file.is_some() || self.parse_blog.is_some()
    }

    #[cfg(test)]
    fn poll_stabilizers_for_test(&mut self) -> Option<StabilizersJobResult> {
        poll_task(&mut self.stabilizers)
    }
}

#[cfg(target_arch = "wasm32")]
struct WebCompileJob {
    tab_id: EditorTabId,
    revision: u64,
    request: CompileRequest,
    source: Box<BlockGraph>,
    viewer: bool,
    started: Instant,
    result: Option<Result<web_compilation::WorkerResult, String>>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
enum CompileProgressPhase {
    Compiler(CompileStage),
    Exporting,
    BuildingView,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone)]
struct CompileProgress {
    tab_id: EditorTabId,
    revision: u64,
    started: Instant,
    phase: Arc<Mutex<CompileProgressPhase>>,
    cancellation: CancellationToken,
}

#[cfg(not(target_arch = "wasm32"))]
impl CompileProgress {
    fn new(tab_id: EditorTabId, revision: u64) -> Self {
        Self {
            tab_id,
            revision,
            started: Instant::now(),
            cancellation: CancellationToken::new(),
            phase: Arc::new(Mutex::new(CompileProgressPhase::Compiler(
                CompileStage::Validation,
            ))),
        }
    }

    fn set_phase(&self, phase: CompileProgressPhase) {
        *self
            .phase
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = phase;
    }

    fn observer(&self) -> impl Fn(CompileStage) + Send + Sync + 'static {
        let progress = self.clone();
        move |stage| progress.set_phase(CompileProgressPhase::Compiler(stage))
    }

    fn label(&self) -> String {
        match *self
            .phase
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            CompileProgressPhase::Compiler(stage) => stage.to_string(),
            CompileProgressPhase::Exporting => "Exporting output".to_string(),
            CompileProgressPhase::BuildingView => "Building view".to_string(),
        }
    }
}

struct ValidationJobResult {
    tab_id: EditorTabId,
    revision: u64,
    result: eyre::Result<BlockGraph>,
}

struct StabilizersJobResult {
    tab_id: EditorTabId,
    revision: u64,
    layer: Option<i32>,
    result: eyre::Result<Vec<StabilizerGenerator>>,
}

struct ImportedBlogFile {
    title: Option<String>,
    buffer: String,
}

type ImportBlogFileJobResult = eyre::Result<Option<ImportedBlogFile>>;

#[cfg(target_arch = "wasm32")]
struct ParseBlogRequest {
    tab_id: EditorTabId,
    revision: u64,
    source: String,
    title: Option<String>,
}

struct ParseBlogJobResult {
    tab_id: EditorTabId,
    revision: u64,
    source: String,
    title: Option<String>,
    result: eyre::Result<ParsedBlog>,
}

struct LiveBlogRequest {
    tab: EditorTabId,
    graph_revision: u64,
    text_revision: u64,
    apply: bool,
}

impl LiveBlogRequest {
    fn matches(&self, tab: &EditorTab) -> bool {
        self.tab == tab.id
            && self.text_revision == tab.import_export.bloq_revision
            && self.graph_revision == tab.graph_state.revision
    }
}

/// Release a stale browser worker even when its owner closed while the
/// next tab's BLOG pane was hidden. A switch alone keeps the job alive.
#[cfg(any(target_arch = "wasm32", test))]
fn cancel_invalidated_live_blog(slot: &mut Option<LiveBlogRequest>, tabs: &EditorTabs) {
    if let Some(request) = slot
        && tabs
            .tab(request.tab)
            .is_none_or(|tab| !request.matches(tab))
    {
        #[cfg(target_arch = "wasm32")]
        web_compilation::cancel_live_blog();
        *slot = None;
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct LiveBlogJobResult {
    request: LiveBlogRequest,
    analysis: LiveBlogAnalysis,
}

/// One debounced task at a time. New typing is retained and scheduled once the
/// obsolete task finishes; its revision-checked result can never replace it.
pub(crate) fn schedule_live_blog(jobs: &mut EditorJobs, tabs: &mut EditorTabs, force: bool) {
    #[cfg(target_arch = "wasm32")]
    cancel_invalidated_live_blog(&mut jobs.live_blog, tabs);
    let tab = tabs.active_mut();
    let graph = &tab.graph_state;
    let text = &mut tab.import_export;
    if force {
        text.request_text_apply(graph.revision);
    }
    if jobs.live_blog.is_some() || jobs.parse_blog_running() {
        return;
    }
    let Some(apply) = text.take_analysis_request(graph) else {
        return;
    };
    let request = LiveBlogRequest {
        tab: tab.id,
        graph_revision: graph.revision,
        text_revision: text.bloq_revision,
        apply,
    };
    // A captured arm has no complete graph to compare against. An explicit
    // replacement needs the parsed graph even if the old text was identical.
    let baseline = graph
        .pending_branch_arm
        .is_none()
        .then(|| text.comparison_source(graph.revision))
        .flatten();
    #[cfg(not(target_arch = "wasm32"))]
    {
        let source = text.bloq_buffer.clone();
        let baseline = baseline.map(str::to_owned);
        jobs.live_blog = Some(AsyncComputeTaskPool::get_or_init(Default::default).spawn(
            async move {
                let analysis =
                    analyze_live_blog_against(&source, request.text_revision, baseline.as_deref());
                LiveBlogJobResult { request, analysis }
            },
        ));
    }
    #[cfg(target_arch = "wasm32")]
    match web_compilation::start_live_blog(&text.bloq_buffer, text.bloq_revision, baseline) {
        Ok(()) => jobs.live_blog = Some(request),
        Err(error) => text.sync_error = Some(error),
    }
}

fn apply_live_blog_result(
    request: LiveBlogRequest,
    analysis: Result<LiveBlogAnalysis, String>,
    tab: &mut EditorTab,
) {
    if !request.matches(tab) {
        return;
    }
    let graph = &tab.graph_state;
    let text = &mut tab.import_export;
    // A failed worker did not produce a replacement index or completions.
    let analysis = match analysis {
        Ok(analysis) => analysis,
        Err(error) => {
            text.sync_error = Some(error);
            return;
        }
    };
    text.install_language(analysis.language);
    if !request.apply {
        return;
    }
    match analysis.result {
        Ok(LiveBlogResult::Changed(parsed)) => {
            tab.graph_state.pending_branch_arm = None;
            tab.graph_state.source_graph = Some(std::sync::Arc::new(parsed.source_graph));
            tab.replace_graph(parsed.graph);
            tab.import_export
                .mark_synchronized(tab.graph_state.revision);
        }
        Ok(LiveBlogResult::Unchanged) => text.mark_synchronized(graph.revision),
        Err(error) => text.sync_error = Some(error),
    }
}

/// Opens the platform file picker and reads one UTF-8 BLOG file without
/// blocking the editor frame. No-op while another BLOG import is active.
pub(crate) fn schedule_import_blog_file_job(
    jobs: &mut EditorJobs,
    notifications: &mut Notifications,
) {
    if jobs.parse_blog_running() {
        notifications.push_warn("BLOG import is already running");
        return;
    }
    jobs.import_blog_file = Some(AsyncComputeTaskPool::get().spawn(async move {
        let Some(file) = rfd::AsyncFileDialog::new()
            .add_filter("BLOG", &["blog"])
            .pick_file()
            .await
        else {
            return Ok(None);
        };
        let file_name = file.file_name();
        Ok(Some(decode_imported_blog_file(
            &file_name,
            file.read().await,
        )?))
    }));
    notifications.record_info("Opened BLOG file picker");
}

fn decode_imported_blog_file(file_name: &str, bytes: Vec<u8>) -> eyre::Result<ImportedBlogFile> {
    Ok(ImportedBlogFile {
        title: std::path::Path::new(file_name)
            .file_stem()
            .and_then(|name| name.to_str())
            .map(str::to_owned),
        buffer: String::from_utf8(bytes).wrap_err("decode BLOG file as UTF-8")?,
    })
}

struct CompileJobResult {
    tab_id: EditorTabId,
    revision: u64,
    result: eyre::Result<CompiledDownload>,
}

struct ViewerCompileJobResult {
    tab_id: EditorTabId,
    revision: u64,
    result: eyre::Result<CompiledBloqView>,
}

struct ConcurrentOpsJobResult {
    tab_id: EditorTabId,
    generation: u64,
    layer_circuits: HashMap<i32, LayerCircuitView>,
    error: Option<String>,
}

/// The lazy detector-slice computation, tagged with the compile generation it ran
/// against so a stale result (a newer compile landed meanwhile) is discarded.
/// `build_detslice` folds its own unavailability into [`DetsliceData`], so there
/// is no `Result` here.
struct DetsliceJobResult {
    tab_id: EditorTabId,
    generation: u64,
    result: DetsliceData,
}

struct ZxSimplificationResult {
    tab_id: EditorTabId,
    key: ZxViewKey,
    result: eyre::Result<SimplifiedZxView>,
}

fn is_cancellation(error: &eyre::Report) -> bool {
    error
        .chain()
        .any(<dyn std::error::Error + 'static>::is::<ComputationCancelled>)
}

/// Cancels only the requesting tab's current compile and clears its pending UI.
pub(crate) fn cancel_editor_compilation(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    tabs: &mut EditorTabs,
    notifications: &mut Notifications,
) {
    if !jobs.cancel_compilation(tab_id) {
        return;
    }
    if let Some(tab) = tabs.tab_mut(tab_id) {
        tab.compile_ui
            .mark_compile_cancelled("Compilation cancelled");
        tab.circuit_viewer.pending_revision = None;
        tab.circuit_viewer.last_error = None;
    }
    notifications.record_info("Compilation cancelled");
}

fn cancel_invalidated_compilation(
    jobs: &mut EditorJobs,
    tabs: &mut EditorTabs,
    notifications: &mut Notifications,
) {
    if let Some((id, revision, viewer_job)) = jobs.compilation_owner()
        && tabs.tab(id).is_none_or(|tab| {
            tab.graph_state.revision != revision
                || (viewer_job && tab.editor_state.mode != crate::resources::EditorMode::Bloq)
        })
    {
        cancel_editor_compilation(jobs, id, tabs, notifications);
    }
}

fn cancel_invalidated_zx(jobs: &mut EditorJobs, tabs: &EditorTabs) {
    if let Some((id, key)) = jobs.zx_owner()
        && tabs.tab(id).is_none_or(|tab| {
            !tab.zx_viewer
                .accepts_simplification(tab.graph_state.revision, key)
        })
    {
        jobs.cancel_zx_simplification(id, key);
    }
}

/// ponytail: one native verifier slot; use per-tab slots if queued previews need
/// more throughput. Cancellation releases stale normalization work at checkpoints.
#[cfg_attr(
    not(target_arch = "wasm32"),
    expect(
        clippy::unnecessary_wraps,
        reason = "browser Worker startup is fallible"
    )
)]
pub(crate) fn schedule_zx_simplification(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    key: ZxViewKey,
) -> Result<(), String> {
    if jobs.zx_simplification_running() {
        return Ok(());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let graph = graph_state.graph.clone();
        let cancellation = CancellationToken::new();
        jobs.zx_request = Some((tab_id, key, cancellation.clone()));
        jobs.zx_simplification = Some(AsyncComputeTaskPool::get().spawn(async move {
            ZxSimplificationResult {
                tab_id,
                key,
                result: cancellation.run(|| {
                    let graph =
                        simplified_zx_graph_with_cancellation(&graph, key.2, &cancellation)?;
                    cancellation.check()?;
                    Ok(SimplifiedZxView::new(graph))
                }),
            }
        }));
    }
    #[cfg(target_arch = "wasm32")]
    {
        web_compilation::start_zx_simplification(&graph_state.graph, key.2)?;
        jobs.web_zx_simplification = Some((tab_id, key));
    }
    Ok(())
}

fn apply_zx_simplification_result(done: ZxSimplificationResult, tabs: &mut EditorTabs) -> bool {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        return false;
    };
    let revision = tab.graph_state.revision;
    let viewer = &mut tab.zx_viewer;
    if done.result.as_ref().is_err_and(is_cancellation) {
        viewer.cancel_simplification(revision, done.key)
    } else {
        viewer.finish_simplification(
            revision,
            done.key,
            done.result.map_err(|error| format!("{error:#}")),
        )
    }
}

/// Spawns a background job validating the current graph, marking validation
/// pending. No-op (with a warning) if one is already running.
pub(crate) fn schedule_validate_graph_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    compile_ui: &mut CompileUiState,
    notifications: &mut Notifications,
) {
    if jobs.validation.is_some() {
        notifications.push_warn("Validation is already running");
        return;
    }
    if graph_state.pending_branch_arm.is_some() {
        notifications.push_warn("Finish or cancel the captured branch arm first");
        return;
    }
    let source = graph_state.resolved_graph();
    let preview = graph_state.graph.clone();
    let revision = graph_state.revision;
    compile_ui.mark_validation_pending(revision);
    let pool = AsyncComputeTaskPool::get();
    jobs.validation = Some(pool.spawn(async move {
        ValidationJobResult {
            tab_id,
            revision,
            result: source.and_then(|source| {
                validate_graph_for_editor(source, preview).wrap_err("validate block graph")
            }),
        }
    }));
    notifications.record_info("Started graph validation");
}

/// Spawns a background job computing the graph's stabilizer generators,
/// optionally restricted to the current layer. No-op if one is already running.
pub(crate) fn schedule_stabilizers_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    layer_only: bool,
    plane_height: i32,
    notifications: &mut Notifications,
) {
    if jobs.stabilizers.is_some() {
        notifications.push_warn("Stabilizer computation is already running");
        return;
    }
    let graph = if layer_only {
        graph_state.graph.layer(plane_height).into_graph()
    } else {
        graph_state.graph.clone()
    };
    let module = graph_state
        .source_graph
        .as_ref()
        .filter(|_| !layer_only && graph_state.is_composed())
        .cloned();
    let revision = graph_state.revision;
    let pool = AsyncComputeTaskPool::get();
    jobs.stabilizers = Some(pool.spawn(async move {
        let source = module.as_deref().unwrap_or(&graph);
        let result = displayed_surfaces(source, &graph).wrap_err("compute stabilizers");
        StabilizersJobResult {
            tab_id,
            revision,
            layer: layer_only.then_some(plane_height),
            result,
        }
    }));
    notifications.record_info("Started stabilizer computation");
}

/// Plans the shown branch arms of `graph` from its authored `source`, which is
/// the graph itself unless it was materialized from modules.
fn displayed_surfaces(
    source: &BlockGraph,
    graph: &BlockGraph,
) -> Result<Vec<StabilizerGenerator>, BlockGraphError> {
    let assignments = graph
        .branch_definitions()
        .iter()
        .map(|branch| (branch.target, branch.shown_true()))
        .collect::<Vec<_>>();
    source.planned_surfaces(&assignments, bloq_graph::ModuleCertificationLimits::DEFAULT)
}

/// Validate the same source used by compile. Only the flat preview may be
/// installed in the viewport, including its current branch choices.
fn validate_graph_for_editor(
    source: BlockGraph,
    preview: BlockGraph,
) -> Result<BlockGraph, BlockGraphError> {
    if source.has_module_structure() || !preview.has_actions() {
        source.validate()?;
    }
    if source.instances.is_empty() && preview.has_actions() {
        return preview.analyze_actions();
    }
    Ok(preview)
}

/// Spawns a background job parsing `blog_buffer` into a graph, optionally
/// renaming the target tab on success. No-op if one is already running.
pub(crate) fn schedule_parse_blog_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    revision: u64,
    title: Option<String>,
    blog_buffer: &str,
    notifications: &mut Notifications,
) {
    if jobs.parse_blog.is_some() {
        notifications.push_warn("BLOG parse is already running");
        return;
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let buffer = blog_buffer.to_owned();
        let pool = AsyncComputeTaskPool::get();
        jobs.parse_blog = Some(pool.spawn(async move {
            let result = parse_blog_for_editor(&buffer);
            ParseBlogJobResult {
                tab_id,
                revision,
                source: buffer,
                title,
                result,
            }
        }));
    }
    #[cfg(target_arch = "wasm32")]
    match web_compilation::start_blog_import(blog_buffer) {
        Ok(()) => {
            jobs.parse_blog = Some(ParseBlogRequest {
                tab_id,
                revision,
                source: blog_buffer.to_owned(),
                title,
            })
        }
        Err(error) => {
            notifications.push_error_report("Cannot start BLOG import", &eyre::eyre!(error));
            return;
        }
    }
    notifications.record_info("Started BLOG parse");
}

fn poll_parse_blog_job(jobs: &mut EditorJobs) -> Option<ParseBlogJobResult> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        poll_task(&mut jobs.parse_blog)
    }
    #[cfg(target_arch = "wasm32")]
    {
        jobs.parse_blog.as_ref()?;
        let result = web_compilation::poll_blog_import()?;
        let request = jobs.parse_blog.take().expect("import request was checked");
        Some(ParseBlogJobResult {
            tab_id: request.tab_id,
            revision: request.revision,
            source: request.source,
            title: request.title,
            result: result.map_err(|error| eyre::eyre!(error)),
        })
    }
}

/// Spawns a background job compiling the graph to the requested download
/// format. No-op if a compile is already running.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn schedule_compile_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    compile_ui: &mut CompileUiState,
    notifications: &mut Notifications,
    request: CompileRequest,
) {
    if !accept_compile_request(jobs, graph_state, notifications) {
        return;
    }
    compile_ui.mark_compile_pending();
    let source = graph_state.resolved_graph();
    let revision = graph_state.revision;
    let progress = CompileProgress::new(tab_id, revision);
    jobs.progress = Some(progress.clone());
    let pool = AsyncComputeTaskPool::get();
    jobs.compile = Some(pool.spawn(async move {
        CompileJobResult {
            tab_id,
            revision,
            result: source
                .and_then(|graph| compilation::compile_downloads(&graph, &request, &progress)),
        }
    }));
    notifications.record_info("Started compilation");
}

/// Spawns a background job compiling the graph into node/edge views for the
/// Bloq viewer. No-op if a compile is already running.
#[cfg(not(target_arch = "wasm32"))]
fn schedule_viewer_compile_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
    request: CompileRequest,
) {
    if !accept_compile_request(jobs, graph_state, notifications) {
        return;
    }
    let source = graph_state.resolved_graph();
    let revision = graph_state.revision;
    let progress = CompileProgress::new(tab_id, revision);
    jobs.progress = Some(progress.clone());
    circuit_viewer.begin_compile(revision);
    let pool = AsyncComputeTaskPool::get();
    jobs.viewer_compile = Some(pool.spawn(async move {
        ViewerCompileJobResult {
            tab_id,
            revision,
            result: source
                .and_then(|graph| compilation::compile_for_viewer(&graph, &request, &progress)),
        }
    }));
    notifications.record_info("Started Bloq viewer compilation");
}

/// Rebuild the viewer from its retained compilation with source choices pinned.
pub(crate) fn request_viewer_branch_pins(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    current_revision: u64,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
    pins: Option<std::collections::BTreeMap<String, bool>>,
) {
    if jobs.compilation_running() || circuit_viewer.is_stale(current_revision) {
        return;
    }
    let Some(input) = circuit_viewer.pinning_input() else {
        return;
    };
    circuit_viewer.begin_compile(current_revision);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let progress = CompileProgress::new(tab_id, current_revision);
        jobs.progress = Some(progress.clone());
        jobs.viewer_compile = Some(AsyncComputeTaskPool::get().spawn(async move {
            ViewerCompileJobResult {
                tab_id,
                revision: current_revision,
                result: progress
                    .cancellation
                    .run(|| compilation::pin_viewer_branches(input, pins)),
            }
        }));
        notifications.record_info("Updating viewer branch selections");
    }
    #[cfg(target_arch = "wasm32")]
    {
        finalize_viewer_compile_result(
            ViewerCompileJobResult {
                tab_id,
                revision: current_revision,
                result: compilation::pin_viewer_branches(input, pins),
            },
            current_revision,
            circuit_viewer,
            notifications,
        );
        if circuit_viewer.concurrent_ops_pending {
            compute_concurrent_ops_now(tab_id, circuit_viewer, notifications);
        }
    }
}

/// Builds a compile request from the UI and starts a viewer compile,
/// reporting a bad request as an error.
pub(crate) fn start_viewer_compile(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    compile_ui: &CompileUiState,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
) {
    match compile_ui.build_request() {
        Ok(request) => schedule_viewer_compile_job(
            jobs,
            tab_id,
            graph_state,
            circuit_viewer,
            notifications,
            request,
        ),
        Err(err) => {
            circuit_viewer.pending_revision = None;
            circuit_viewer.last_error = Some(err.clone());
            notifications.push_error(err);
        }
    }
}

/// WASM path: starts the browser compiler worker and returns before painting.
#[cfg(target_arch = "wasm32")]
pub(crate) fn schedule_compile_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    compile_ui: &mut CompileUiState,
    notifications: &mut Notifications,
    request: CompileRequest,
) {
    if !accept_compile_request(jobs, graph_state, notifications) {
        return;
    }
    compile_ui.mark_compile_pending();
    match start_web_compile(jobs, tab_id, graph_state, request, false) {
        Ok(()) => notifications.record_info("Started compilation"),
        Err(err) => {
            compile_ui.mark_compile_failed(&err);
            notifications.push_error(err);
        }
    }
}

/// WASM path: starts the browser compiler worker and returns before painting.
#[cfg(target_arch = "wasm32")]
fn schedule_viewer_compile_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
    request: CompileRequest,
) {
    if !accept_compile_request(jobs, graph_state, notifications) {
        return;
    }
    circuit_viewer.begin_compile(graph_state.revision);
    match start_web_compile(jobs, tab_id, graph_state, request, true) {
        Ok(()) => notifications.record_info("Started Bloq viewer compilation"),
        Err(err) => {
            circuit_viewer.pending_revision = None;
            circuit_viewer.last_error = Some(err.clone());
            notifications.push_error(err);
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn start_web_compile(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    graph_state: &GraphState,
    request: CompileRequest,
    viewer: bool,
) -> Result<(), String> {
    let source = Box::new(
        graph_state
            .resolved_graph()
            .map_err(|err| err.to_string())?,
    );
    web_compilation::start(&source, &request)?;
    jobs.web_compile = Some(WebCompileJob {
        tab_id,
        revision: graph_state.revision,
        request,
        source,
        viewer,
        started: Instant::now(),
        result: None,
    });
    Ok(())
}

/// Check whether a compile may start on the desktop or web editor.
fn accept_compile_request(
    jobs: &EditorJobs,
    graph_state: &GraphState,
    notifications: &mut Notifications,
) -> bool {
    if jobs.compilation_running() {
        notifications.push_warn("Compilation is already running");
        return false;
    }
    if graph_state.pending_branch_arm.is_some() {
        notifications.push_warn("Finish or cancel the captured branch arm first");
        return false;
    }
    true
}

pub(crate) fn request_concurrent_ops(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
    enabled: bool,
) {
    if !enabled || !circuit_viewer.layer_circuits.is_empty() {
        circuit_viewer.set_concurrent_ops(enabled);
        return;
    }
    if circuit_viewer.concurrent_ops_pending || circuit_viewer.concurrent_ops_error.is_some() {
        return;
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = jobs;
        compute_concurrent_ops_now(tab_id, circuit_viewer, notifications);
    }
    #[cfg(not(target_arch = "wasm32"))]
    schedule_concurrent_ops_job(jobs, tab_id, circuit_viewer, notifications);
}

fn run_concurrent_ops(tab_id: EditorTabId, inputs: ConcurrentOpsInputs) -> ConcurrentOpsJobResult {
    let (layer_circuits, error) =
        build_concurrent_layer_views(&inputs.program, &inputs.viewer_graph, inputs.source_offset);
    ConcurrentOpsJobResult {
        tab_id,
        generation: inputs.generation,
        layer_circuits,
        error,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn schedule_concurrent_ops_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
) {
    let Some(inputs) = circuit_viewer.concurrent_ops_inputs() else {
        return;
    };
    circuit_viewer.begin_concurrent_ops();
    if jobs.concurrent_ops.is_some() {
        return;
    }
    jobs.concurrent_ops =
        Some(AsyncComputeTaskPool::get().spawn(async move { run_concurrent_ops(tab_id, inputs) }));
    notifications.record_info("Building concurrent ops");
}

#[cfg(not(target_arch = "wasm32"))]
fn schedule_pending_concurrent_ops_job(
    jobs: &mut EditorJobs,
    tabs: &mut EditorTabs,
    notifications: &mut Notifications,
) {
    if jobs.concurrent_ops.is_some() {
        return;
    }
    if let Some(tab) = tabs
        .active_first_mut()
        .find(|tab| tab.circuit_viewer.concurrent_ops_pending)
    {
        schedule_concurrent_ops_job(jobs, tab.id, &mut tab.circuit_viewer, notifications);
    }
}

/// WASM tasks run on the UI thread, matching the existing detector-slice policy.
#[cfg(any(target_arch = "wasm32", test))]
fn compute_concurrent_ops_now(
    tab_id: EditorTabId,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
) {
    let Some(inputs) = circuit_viewer.concurrent_ops_inputs() else {
        return;
    };
    circuit_viewer.begin_concurrent_ops();
    finalize_concurrent_ops_result(
        run_concurrent_ops(tab_id, inputs),
        circuit_viewer,
        notifications,
    );
}

/// A recompile invalidates the layers of an enabled Concurrent Ops view.
/// Browser builds have no background layer task to keep polling alive.
#[cfg(any(target_arch = "wasm32", test))]
fn compute_pending_concurrent_ops_now(tabs: &mut EditorTabs, notifications: &mut Notifications) {
    for tab in tabs.tabs_mut() {
        if tab.circuit_viewer.concurrent_ops_pending {
            compute_concurrent_ops_now(tab.id, &mut tab.circuit_viewer, notifications);
        }
    }
}

/// Applies detector/observable slice visibility, computing their shared cache
/// lazily the first time either overlay is enabled for the current compile.
///
/// - Enabling with the cache already computed activates the mode instantly.
/// - Enabling with no cache kicks the [`build_detslice`] job (native) or runs it
///   inline (wasm) and marks the viewer pending; the mode activates when the
///   result lands.
/// - Disabling turns the mode off and drops any intent to activate on completion;
///   the cache is kept for the next enable.
pub(crate) fn request_detslice(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
    visibility: SliceVisibility,
) {
    if !visibility.any() {
        circuit_viewer.set_slice_visibility(visibility);
        circuit_viewer.cancel_detslice_pending();
        return;
    }
    if circuit_viewer.detslice_pending.is_some() {
        circuit_viewer.begin_detslice(visibility);
        return;
    }
    if circuit_viewer.detslice_computed {
        circuit_viewer.set_slice_visibility(visibility);
        return;
    }

    #[cfg(target_arch = "wasm32")]
    {
        let _ = jobs;
        compute_detslice_now(tab_id, circuit_viewer, notifications, visibility);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        schedule_detslice_job(jobs, tab_id, circuit_viewer, notifications, visibility);
    }
}

/// Spawns the native detector-slice job from retained compile inputs.
#[cfg(not(target_arch = "wasm32"))]
fn schedule_detslice_job(
    jobs: &mut EditorJobs,
    tab_id: EditorTabId,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
    visibility: SliceVisibility,
) {
    let Some(inputs) = circuit_viewer.detslice_inputs() else {
        return;
    };
    circuit_viewer.begin_detslice(visibility);
    if jobs.detslice.is_some() {
        return;
    }
    let pool = AsyncComputeTaskPool::get();
    jobs.detslice = Some(pool.spawn(async move {
        DetsliceJobResult {
            tab_id,
            generation: inputs.generation,
            result: build_detslice(
                &inputs.program,
                &inputs.viewer_graph,
                inputs.source_offset,
                inputs.compile_config,
            ),
        }
    }));
    notifications.record_info("Computing detector slices");
}

#[cfg(not(target_arch = "wasm32"))]
fn schedule_pending_detslice_job(
    jobs: &mut EditorJobs,
    tabs: &mut EditorTabs,
    notifications: &mut Notifications,
) {
    if jobs.detslice.is_some() {
        return;
    }
    for tab in tabs.active_first_mut() {
        if let Some(visibility) = tab.circuit_viewer.detslice_pending
            && !tab.circuit_viewer.detslice_computed
        {
            schedule_detslice_job(
                jobs,
                tab.id,
                &mut tab.circuit_viewer,
                notifications,
                visibility,
            );
            return;
        }
    }
}

/// WASM path: computes the detector-slice overlay synchronously and finalizes it.
/// The first toggle therefore hitches while the tape is built. `AsyncComputeTaskPool`
/// does exist on the web target, but its single-threaded backend only advances a
/// spawned task when polled, on the main thread — so spawning buys no concurrency
/// here; we compute inline and finalize in one step.
#[cfg(target_arch = "wasm32")]
fn compute_detslice_now(
    tab_id: EditorTabId,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
    visibility: SliceVisibility,
) {
    let Some(inputs) = circuit_viewer.detslice_inputs() else {
        return;
    };
    circuit_viewer.begin_detslice(visibility);
    let done = DetsliceJobResult {
        tab_id,
        generation: inputs.generation,
        result: build_detslice(
            &inputs.program,
            &inputs.viewer_graph,
            inputs.source_offset,
            inputs.compile_config,
        ),
    };
    finalize_detslice_result(done, circuit_viewer, notifications);
}

/// Marks validation stale when the graph changes, so the compile panel never
/// shows a pass for an edited graph.
fn sync_compile_readiness_system(
    mut tabs: ResMut<EditorTabs>,
    mut checked: Local<Option<(EditorTabId, u64)>>,
) {
    let tab = tabs.active();
    let key = (tab.id, tab.graph_state.revision);
    if *checked == Some(key) {
        return;
    }
    *checked = Some(key);
    tabs.active_mut()
        .compile_ui
        .mark_stale_if_graph_changed(key.1);
}

fn poll_task<T>(slot: &mut Option<Task<T>>) -> Option<T> {
    let mut task = slot.take()?;
    match future::block_on(future::poll_once(&mut task)) {
        Some(done) => Some(done),
        None => {
            *slot = Some(task);
            None
        }
    }
}

fn finalize_compile_result(
    done: CompileJobResult,
    current_revision: u64,
    compile_ui: &mut CompileUiState,
    notifications: &mut Notifications,
) {
    if done.revision != current_revision {
        compile_ui.mark_compile_cancelled(format!(
            "Compile finished for an older graph revision (r{}); current graph is r{}. Compile again to download output.",
            done.revision, current_revision
        ));
        notifications.push_warn("Discarded stale compile result due to newer graph edits");
        return;
    }

    match done.result {
        Ok(output) => {
            for warning in output.warnings {
                notifications.push_warn(warning);
            }
            match crate::utils::save_download(&output.file_name, &output.contents) {
                Ok(Some(location)) => {
                    notifications.push_info(format!("Downloaded compiled output to {}", location));
                    compile_ui.mark_compile_succeeded("Downloaded 1 output file".to_string());
                }
                Ok(None) => {
                    compile_ui.compile_state = crate::resources::CompileExecutionState::Idle;
                    compile_ui.compile_message = "Compile download canceled.".to_string();
                    notifications.push_warn("Compile download canceled");
                }
                Err(err) => {
                    compile_ui.mark_compile_failed(format!("Download failed: {err:#}"));
                    notifications.push_error_report("Failed to download compiled output", &err);
                }
            }
        }
        Err(err) if is_cancellation(&err) => {
            compile_ui.mark_compile_cancelled("Compilation cancelled");
            notifications.record_info("Compilation cancelled");
        }
        Err(err) => {
            compile_ui.mark_compile_failed(format!("{err:#}"));
            notifications.push_error_report("Compilation failed", &err);
        }
    }
}

fn finalize_viewer_compile_result(
    done: ViewerCompileJobResult,
    current_revision: u64,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
) {
    if done.revision != current_revision {
        circuit_viewer.pending_revision = None;
        circuit_viewer.last_error = None;
        notifications.push_warn("Discarded stale Bloq viewer result due to newer graph edits");
        return;
    }
    match done.result {
        Ok(output) => {
            for warning in &output.warnings {
                notifications.push_warn(warning);
            }
            let loaded_nodes = output.nodes.len();
            circuit_viewer.finish_compile(done.revision, output);
            notifications.push_info(format!("Loaded {} Bloq nodes into viewer", loaded_nodes));
        }
        Err(err) if is_cancellation(&err) => {
            circuit_viewer.pending_revision = None;
            circuit_viewer.last_error = None;
            notifications.record_info("Bloq viewer compilation cancelled");
        }
        Err(err) => {
            circuit_viewer.pending_revision = None;
            circuit_viewer.last_error = Some(format!("{err:#}"));
            notifications.push_error_report("Bloq viewer compilation failed", &err);
        }
    }
}

fn finalize_concurrent_ops_result(
    done: ConcurrentOpsJobResult,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
) {
    let error = done.error.clone();
    if circuit_viewer.finish_concurrent_ops(done.generation, done.layer_circuits, done.error)
        && let Some(error) = error
    {
        notifications.push_warn(format!("Concurrent ops unavailable: {error}"));
    }
}

fn apply_concurrent_ops_result_to_tab(
    tabs: &mut EditorTabs,
    done: ConcurrentOpsJobResult,
    notifications: &mut Notifications,
) {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        notifications.push_warn("Discarded concurrent ops for a closed tab");
        return;
    };
    finalize_concurrent_ops_result(done, &mut tab.circuit_viewer, notifications);
}

/// Installs a finished detector-slice computation onto a viewer, discarding a
/// result that a newer compile has made stale (checked against the viewer's
/// current compile revision inside `finish_detslice`).
fn finalize_detslice_result(
    done: DetsliceJobResult,
    circuit_viewer: &mut BloqViewerState,
    notifications: &mut Notifications,
) {
    let reason = done.result.unavailable_reason.clone();
    if circuit_viewer.finish_detslice(done.generation, done.result)
        && let Some(reason) = reason
    {
        notifications.push_warn(format!("Detector slices unavailable: {reason}"));
    }
}

fn apply_detslice_result_to_tab(
    tabs: &mut EditorTabs,
    done: DetsliceJobResult,
    notifications: &mut Notifications,
) {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        notifications.push_warn("Discarded detector-slice result for a closed tab");
        return;
    };
    finalize_detslice_result(done, &mut tab.circuit_viewer, notifications);
}

enum ValidationOutcome {
    Stale,
    Passed,
    Failed(String),
}

/// Install the validated graph only if its source revision is still current.
fn apply_validation_outcome(
    compile_ui: &mut CompileUiState,
    graph_state: &mut GraphState,
    done: ValidationJobResult,
) -> ValidationOutcome {
    compile_ui.pending_revision = None;
    if done.revision != graph_state.revision {
        compile_ui.validation_state = ValidationState::Unknown;
        compile_ui.validation_message =
            "Validation finished on an older revision. Re-run validation.".to_string();
        compile_ui.validated_revision = None;
        return ValidationOutcome::Stale;
    }
    match done.result {
        Ok(graph) => {
            graph_state.graph = graph.clone();
            if let Some(snapshot) = graph_state.history.get_mut(graph_state.current_index) {
                snapshot.graph = graph;
                snapshot.invalidate_snapshot_cache();
            }
            compile_ui.validation_state = ValidationState::Passed;
            compile_ui.validation_message =
                "Validation passed. Graph is compile-ready.".to_string();
            compile_ui.validated_revision = Some(done.revision);
            ValidationOutcome::Passed
        }
        Err(err) => {
            // Flatten the report chain once; the chip tooltip and the caller's
            // toast share the same rendered String.
            let rendered = format!("{err:#}");
            compile_ui.validation_state = ValidationState::Failed;
            compile_ui.validation_message = rendered.clone();
            compile_ui.validated_revision = Some(done.revision);
            ValidationOutcome::Failed(rendered)
        }
    }
}

enum StabilizersOutcome {
    Stale,
    Computed(usize),
    Failed(eyre::Report),
}

fn apply_stabilizers_outcome(
    editor_state: &mut EditorState,
    graph_state: &mut GraphState,
    done: StabilizersJobResult,
) -> StabilizersOutcome {
    if done.revision != graph_state.revision
        || editor_state.mode != crate::resources::EditorMode::View
        || done.layer
            != editor_state
                .view_current_layer_only
                .then_some(editor_state.plane_height)
    {
        return StabilizersOutcome::Stale;
    }
    match done.result {
        Ok(stabilizers) => {
            editor_state.stabilizers = stabilizers;
            editor_state.current_stabilizer_index = 0;
            editor_state.show_stabilizers = !editor_state.stabilizers.is_empty();
            graph_state.needs_rerender = true;
            StabilizersOutcome::Computed(editor_state.stabilizers.len())
        }
        Err(err) => StabilizersOutcome::Failed(err),
    }
}

fn apply_validation_result_to_tab(
    tabs: &mut EditorTabs,
    done: ValidationJobResult,
    notifications: &mut Notifications,
) {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        notifications.push_warn("Discarded validation result for a closed tab");
        return;
    };
    match apply_validation_outcome(&mut tab.compile_ui, &mut tab.graph_state, done) {
        ValidationOutcome::Stale => {
            notifications.push_warn(format!("Validation result is stale for {}", tab.title));
        }
        ValidationOutcome::Passed => {
            notifications.push_info(format!("Validation passed for {}", tab.title));
        }
        ValidationOutcome::Failed(err) => {
            notifications.push_error(format!("Validation failed for {}: {}", tab.title, err));
        }
    }
}

fn apply_stabilizers_result_to_tab(
    tabs: &mut EditorTabs,
    done: StabilizersJobResult,
    notifications: &mut Notifications,
) {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        notifications.push_warn("Discarded stabilizer result for a closed tab");
        return;
    };
    match apply_stabilizers_outcome(&mut tab.editor_state, &mut tab.graph_state, done) {
        StabilizersOutcome::Stale => {
            notifications.push_warn(format!(
                "Discarded stale stabilizer result for {}",
                tab.title
            ));
        }
        StabilizersOutcome::Computed(count) => {
            notifications.push_info(format!("Computed {} stabilizers for {}", count, tab.title));
        }
        StabilizersOutcome::Failed(err) => {
            notifications.push_error_report(
                &format!("Failed to compute stabilizers for {}", tab.title),
                &err,
            );
        }
    }
}

fn apply_parse_blog_result_to_tab(
    tabs: &mut EditorTabs,
    done: ParseBlogJobResult,
    notifications: &mut Notifications,
) {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        notifications.push_warn("Discarded BLOG parse result for a closed tab");
        return;
    };
    if done.revision != tab.graph_state.revision || done.source != tab.import_export.bloq_buffer {
        notifications.push_warn(format!(
            "Discarded stale BLOG parse result for {}",
            tab.title
        ));
        return;
    }
    match done.result {
        Ok(parsed) => {
            install_graph_into_tab(tab, parsed.graph, Some(parsed.source_graph), done.title);
            // This graph was parsed from the exact draft checked above.
            tab.import_export
                .mark_synchronized(tab.graph_state.revision);
            notifications.push_info(format!("Loaded graph into {}", tab.title));
        }
        Err(err) => {
            notifications.push_error_report("Failed to parse BLOG buffer", &err);
        }
    }
}

/// Install a graph, reset the dependent state and frame the tab's camera.
pub(super) fn install_graph_into_tab(
    tab: &mut EditorTab,
    graph: BlockGraph,
    program: Option<bloq_graph::BlockGraph>,
    title: Option<String>,
) {
    tab.graph_state.pending_branch_arm = None;
    tab.graph_state.source_graph = program.map(std::sync::Arc::new);
    tab.replace_graph(graph);
    tab.reframe();
    if let Some(title) = title {
        tab.set_title(title);
    }
}

fn apply_compile_result_to_tab(
    tabs: &mut EditorTabs,
    done: CompileJobResult,
    notifications: &mut Notifications,
) {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        notifications.push_warn("Discarded compile result for a closed tab");
        return;
    };
    finalize_compile_result(
        done,
        tab.graph_state.revision,
        &mut tab.compile_ui,
        notifications,
    );
}

fn apply_viewer_compile_result_to_tab(
    tabs: &mut EditorTabs,
    done: ViewerCompileJobResult,
    notifications: &mut Notifications,
) {
    let Some(tab) = tabs.tab_mut(done.tab_id) else {
        notifications.push_warn("Discarded Bloq viewer result for a closed tab");
        return;
    };
    finalize_viewer_compile_result(
        done,
        tab.graph_state.revision,
        &mut tab.circuit_viewer,
        notifications,
    );
}

/// Route completed work by stable tab ID, even across switches and closes.
fn poll_editor_jobs_system(
    mut jobs: ResMut<EditorJobs>,
    mut tabs: ResMut<EditorTabs>,
    mut notifications: ResMut<Notifications>,
    mut ui_intents: ResMut<UiIntentBuffer>,
    mut camera_transform: Single<&mut Transform, With<EditorCamera>>,
) {
    cancel_invalidated_compilation(&mut jobs, &mut tabs, &mut notifications);
    cancel_invalidated_zx(&mut jobs, &tabs);
    #[cfg(target_arch = "wasm32")]
    cancel_invalidated_live_blog(&mut jobs.live_blog, &tabs);

    #[cfg(not(target_arch = "wasm32"))]
    if let Some(done) = poll_task(&mut jobs.zx_simplification) {
        jobs.zx_request = None;
        apply_zx_simplification_result(done, &mut tabs);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some((tab_id, key)) = jobs.web_zx_simplification
        && let Some(result) = web_compilation::poll_zx_simplification()
    {
        jobs.web_zx_simplification = None;
        apply_zx_simplification_result(
            ZxSimplificationResult {
                tab_id,
                key,
                result: result.map_err(eyre::Report::msg),
            },
            &mut tabs,
        );
    }

    if let Some(done) = poll_task(&mut jobs.validation) {
        apply_validation_result_to_tab(&mut tabs, done, &mut notifications);
    }
    if let Some(done) = poll_task(&mut jobs.stabilizers) {
        apply_stabilizers_result_to_tab(&mut tabs, done, &mut notifications);
    }

    if let Some(done) = poll_task(&mut jobs.import_blog_file) {
        match done {
            Ok(Some(file)) => ui_intents.push(UiIntent::LoadBlogFile {
                title: file.title,
                buffer: file.buffer,
            }),
            Ok(None) => {}
            Err(err) => notifications.push_error_report("Failed to read BLOG file", &err),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    let live_done = poll_task(&mut jobs.live_blog).map(|done| (done.request, Ok(done.analysis)));
    #[cfg(target_arch = "wasm32")]
    let live_done = web_compilation::poll_live_blog().and_then(|result| {
        let request = jobs.live_blog.take()?;
        Some((request, result))
    });
    if let Some((request, analysis)) = live_done
        && let Some(tab) = tabs.tab_mut(request.tab)
    {
        apply_live_blog_result(request, analysis, tab);
    }

    if let Some(done) = poll_parse_blog_job(&mut jobs) {
        let active = done.tab_id == tabs.active().id;
        apply_parse_blog_result_to_tab(&mut tabs, done, &mut notifications);
        if active {
            apply_camera_setting(&mut camera_transform, &tabs.active().camera_settings);
        }
    }
    // Parsing may have replaced the source since the first cancellation check.
    cancel_invalidated_compilation(&mut jobs, &mut tabs, &mut notifications);
    let (download, viewer) = jobs.poll_compilation();
    if let Some(done) = download {
        apply_compile_result_to_tab(&mut tabs, done, &mut notifications);
    }
    if let Some(done) = viewer {
        apply_viewer_compile_result_to_tab(&mut tabs, done, &mut notifications);
        #[cfg(target_arch = "wasm32")]
        compute_pending_concurrent_ops_now(&mut tabs, &mut notifications);
    }
    if let Some(done) = poll_task(&mut jobs.concurrent_ops) {
        apply_concurrent_ops_result_to_tab(&mut tabs, done, &mut notifications);
    }
    if let Some(done) = poll_task(&mut jobs.detslice) {
        apply_detslice_result_to_tab(&mut tabs, done, &mut notifications);
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        schedule_pending_concurrent_ops_job(&mut jobs, &mut tabs, &mut notifications);
        schedule_pending_detslice_job(&mut jobs, &mut tabs, &mut notifications);
    }
}

// ============================================================================
// Compile and validation UI state
// ============================================================================

const VALIDATION_READY_MESSAGE: &str = "Run validation to check graph validity.";

/// Result of the background structural-validation job for the current graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub(crate) enum ValidationState {
    Unknown,
    Pending,
    Passed,
    Failed,
}

pub(crate) use bloq_editor_worker::CompileOutputFormat;

/// Progress of the background compile job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Display)]
pub(crate) enum CompileExecutionState {
    Idle,
    Pending,
    Succeeded,
    Failed,
    Cancelled,
}

/// The parameters of one compile request.
#[derive(Debug, Clone)]
pub(crate) struct CompileRequest {
    pub(crate) code_distance: u32,
    pub(crate) format: CompileOutputFormat,
    pub(crate) prepare_t_with_mpps: bool,
}

/// UI state for the compile panel: validation status, code distance input, output format, and
/// compilation progress.
#[derive(Debug, Clone)]
pub(crate) struct CompileUiState {
    pub(crate) validation_state: ValidationState,
    pub(crate) validation_message: String,
    pub(crate) validated_revision: Option<u64>,
    pub(crate) pending_revision: Option<u64>,
    pub(crate) code_distance_input: String,
    pub(crate) format: CompileOutputFormat,
    pub(crate) prepare_t_with_mpps: bool,
    pub(crate) compile_state: CompileExecutionState,
    pub(crate) compile_message: String,
}

impl CompileUiState {
    /// Parses the distance input and assembles a [`CompileRequest`].
    ///
    /// # Errors
    ///
    /// Returns a user-facing message if the distance field is empty, not a
    /// number, or not a distance the compiler accepts. The last check defers to
    /// [`CompileConfig::is_valid_distance`] rather than restating the rule, so
    /// the panel rejects `d = 4` here instead of letting a background job fail
    /// with it minutes later.
    pub(crate) fn build_request(&self) -> Result<CompileRequest, String> {
        let trimmed = self.code_distance_input.trim();
        if trimmed.is_empty() {
            return Err("Compile distance d is required".to_string());
        }
        let code_distance = trimmed
            .parse::<u32>()
            .map_err(|_| format!("Invalid compile distance '{trimmed}'"))?;
        if !CompileConfig::is_valid_distance(code_distance) {
            return Err(format!(
                "Compile distance d must be odd and in 3..={MAX_CODE_DISTANCE}, got {code_distance}"
            ));
        }
        Ok(CompileRequest {
            code_distance,
            format: self.format,
            prepare_t_with_mpps: self.prepare_t_with_mpps,
        })
    }

    pub(crate) fn mark_validation_pending(&mut self, revision: u64) {
        self.validation_state = ValidationState::Pending;
        self.validation_message = "Validation in progress...".to_string();
        self.validated_revision = None;
        self.pending_revision = Some(revision);
    }

    /// Downgrades validation status to stale when the graph has advanced past
    /// the validated (or in-flight) revision, so the UI never shows a pass that
    /// no longer applies.
    pub(crate) fn mark_stale_if_graph_changed(&mut self, current_revision: u64) {
        if self
            .pending_revision
            .is_some_and(|revision| revision != current_revision)
        {
            let stale_pending_message = "Validation is running on an older revision and will be discarded if edits continue.";
            if self.validation_message != stale_pending_message {
                self.validation_message = stale_pending_message.to_string();
            }
            return;
        }
        if self
            .validated_revision
            .is_some_and(|revision| revision != current_revision)
        {
            self.validation_state = ValidationState::Unknown;
            self.validation_message =
                "Validation is stale because graph changed. Re-run validation.".to_string();
            self.validated_revision = None;
        }
    }

    fn mark_compile_pending(&mut self) {
        self.compile_state = CompileExecutionState::Pending;
        self.compile_message = "Compilation in progress...".to_string();
    }

    fn mark_compile_succeeded(&mut self, message: impl Into<String>) {
        self.compile_state = CompileExecutionState::Succeeded;
        self.compile_message = message.into();
    }

    fn mark_compile_failed(&mut self, message: impl Into<String>) {
        self.compile_state = CompileExecutionState::Failed;
        self.compile_message = message.into();
    }

    fn mark_compile_cancelled(&mut self, message: impl Into<String>) {
        self.compile_state = CompileExecutionState::Cancelled;
        self.compile_message = message.into();
    }

    /// Clears validation and compile status after the graph is replaced
    /// wholesale (load, import, clear).
    pub(crate) fn reset_for_new_graph(&mut self) {
        self.validation_state = ValidationState::Unknown;
        self.validation_message = VALIDATION_READY_MESSAGE.to_string();
        self.validated_revision = None;
        self.pending_revision = None;
        self.compile_state = CompileExecutionState::Idle;
        self.compile_message = "Graph changed. Compile again to download output.".to_string();
    }
}

impl Default for CompileUiState {
    fn default() -> Self {
        Self {
            validation_state: ValidationState::Unknown,
            validation_message: VALIDATION_READY_MESSAGE.to_string(),
            validated_revision: None,
            pending_revision: None,
            code_distance_input: "3".to_string(),
            format: CompileOutputFormat::Stim,
            prepare_t_with_mpps: false,
            compile_state: CompileExecutionState::Idle,
            compile_message: "Click Compile to download the generated output.".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::resources::TestApp as _;
    #[test]
    fn compile_readiness_preserves_unvalidated_messages_and_skips_unchanged_ticks() {
        use super::*;
        let mut app = App::new();
        app.init_resource::<EditorTabs>()
            .add_systems(Update, sync_compile_readiness_system);
        app.update();
        let first = app.world().resource_ref::<EditorTabs>().last_changed();
        app.update();
        assert_eq!(
            app.world().resource_ref::<EditorTabs>().last_changed(),
            first
        );
        assert_eq!(
            app.tab().compile_ui.validation_message,
            VALIDATION_READY_MESSAGE
        );

        let tab = app.tab_mut();
        let done = ValidationJobResult {
            tab_id: tab.id,
            revision: tab.graph_state.revision,
            result: Ok(BlockGraph::new()),
        };
        tab.graph_state.commit();
        assert!(matches!(
            apply_validation_outcome(&mut tab.compile_ui, &mut tab.graph_state, done),
            ValidationOutcome::Stale
        ));
        app.update();
        app.update();
        assert_eq!(
            app.tab().compile_ui.validation_message,
            "Validation finished on an older revision. Re-run validation."
        );

        let tab = app.tab_mut();
        tab.compile_ui.validated_revision = Some(tab.graph_state.revision);
        tab.compile_ui.validation_state = ValidationState::Passed;
        tab.graph_state.commit();
        app.update();
        assert_eq!(
            app.tab().compile_ui.validation_message,
            "Validation is stale because graph changed. Re-run validation."
        );
        assert_eq!(app.tab().compile_ui.validated_revision, None);
        assert_eq!(
            app.tab().compile_ui.validation_state,
            ValidationState::Unknown
        );
    }

    #[test]
    fn background_comparison_preserves_comment_only_history_and_checks_real_changes() {
        use super::*;
        let source = "BLOG 1.0\n0: ZXZ [0,0,0]\n";
        assert!(matches!(
            analyze_live_blog_against(&format!("{source}# comment\n"), 1, Some(source)).result,
            Ok(LiveBlogResult::Unchanged)
        ));
        for (edited, baseline) in [
            ("BLOG 1.0\n0: XZZ [0,0,0]\n", Some(source)),
            (source, None),
            (source, Some("unfinished")),
        ] {
            assert!(matches!(
                analyze_live_blog_against(edited, 1, baseline).result,
                Ok(LiveBlogResult::Changed(_))
            ));
        }
        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        let graph = &mut tab.graph_state;
        let parsed = parse_blog_for_editor(source).unwrap();
        graph.graph = parsed.graph;
        graph.source_graph = Some(std::sync::Arc::new(parsed.source_graph));
        let text = &mut tab.import_export;
        text.refresh_from_graph(graph);
        assert!(text.comparison_source(graph.revision).is_some());
        assert!(text.comparison_source(graph.revision + 1).is_none());
        let edited = format!("{source}# retained\n");
        text.set_bloq_buffer(edited.clone());
        let analysis = analyze_live_blog_against(
            &edited,
            text.bloq_revision,
            text.comparison_source(graph.revision),
        );
        apply_live_blog_result(
            LiveBlogRequest {
                tab: EditorTabId::new(1),
                graph_revision: graph.revision,
                text_revision: text.bloq_revision,
                apply: true,
            },
            Ok(analysis),
            tab,
        );
        let text = &mut tab.import_export;
        let graph = &tab.graph_state;
        assert_eq!(graph.revision, 0);
        assert_eq!(graph.history.len(), 1);
        assert_eq!(text.bloq_buffer, edited);
        text.sync_conflict = true;
        assert!(text.comparison_source(graph.revision).is_none());
    }

    #[test]
    fn failed_language_only_job_keeps_prior_cursor_navigation() {
        use super::*;
        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        let text = &mut tab.import_export;
        let source = "BLOG 1.0\n0: ZXZ [0,0,0]\n";
        text.set_bloq_buffer(source.into());
        text.install_language(analyze_live_blog(source, text.bloq_revision).language);
        apply_live_blog_result(
            LiveBlogRequest {
                tab: tab.id,
                graph_revision: tab.graph_state.revision,
                text_revision: text.bloq_revision,
                apply: false,
            },
            Err("worker failed".into()),
            tab,
        );
        let text = &tab.import_export;
        assert_eq!(text.sync_error.as_deref(), Some("worker failed"));
        let cursor = source.find("ZXZ").unwrap();
        assert!(
            text.elements_at_cursor(cursor)
                .unwrap()
                .contains(&GraphElement::Block(IVec3::ZERO))
        );
    }

    #[test]
    fn unchanged_result_cannot_synchronize_a_newer_draft_or_graph() {
        use super::*;
        for newer_graph in [false, true] {
            let mut tabs = EditorTabs::default();
            let tab = tabs.active_mut();
            let graph = &mut tab.graph_state;
            let text = &mut tab.import_export;
            text.refresh_from_graph(graph);
            text.set_bloq_buffer(format!("{}\n# comment", text.bloq_buffer));
            let request = LiveBlogRequest {
                tab: EditorTabId::new(1),
                graph_revision: graph.revision,
                text_revision: text.bloq_revision,
                apply: true,
            };
            if newer_graph {
                graph.commit();
            } else {
                text.set_bloq_buffer("incomplete newer draft".into());
            }
            apply_live_blog_result(
                request,
                Ok(LiveBlogAnalysis {
                    language: Default::default(),
                    result: Ok(LiveBlogResult::Unchanged),
                }),
                tab,
            );
            let text = &mut tab.import_export;
            assert!(text.blocks_graph_editing());
        }
    }

    #[test]
    fn live_blog_result_rejects_newer_text_or_graph_and_retains_comments() {
        use super::*;
        for stale in ["none", "text", "graph"] {
            let mut tabs = EditorTabs::default();
            let tab = tabs.active_mut();
            let graph = &mut tab.graph_state;
            let text = &mut tab.import_export;
            text.refresh_from_graph(graph);
            let source = "BLOG 1.0\n0: ZXZ [0,0,0]\n# keep comment\n";
            text.set_bloq_buffer(source.into());
            let request = LiveBlogRequest {
                tab: EditorTabId::new(1),
                graph_revision: graph.revision,
                text_revision: text.bloq_revision,
                apply: true,
            };
            let analysis = analyze_live_blog(source, text.bloq_revision);
            if stale == "text" {
                text.set_bloq_buffer("unfinished".into());
            }
            if stale == "graph" {
                graph.commit();
            }
            apply_live_blog_result(request, Ok(analysis), tab);
            let text = &mut tab.import_export;
            let graph = &tab.graph_state;
            assert_eq!(graph.graph.block_count(), usize::from(stale == "none"));
            assert_eq!(
                text.bloq_buffer,
                if stale == "text" {
                    "unfinished"
                } else {
                    source
                }
            );
            assert_eq!(text.blocks_graph_editing(), stale != "none");
        }
    }

    #[test]
    fn browser_live_blog_keeps_a_background_owner_but_releases_a_closed_tab() {
        use super::{LiveBlogRequest, cancel_invalidated_live_blog};
        let mut tabs = EditorTabs::default();
        let owner = tabs.active();
        let id = owner.id;
        let mut slot = Some(LiveBlogRequest {
            tab: id,
            graph_revision: owner.graph_state.revision,
            text_revision: owner.import_export.bloq_revision,
            apply: false,
        });
        tabs.open_empty();
        cancel_invalidated_live_blog(&mut slot, &tabs);
        assert!(slot.is_some());
        tabs.close(id);
        cancel_invalidated_live_blog(&mut slot, &tabs);
        assert!(slot.is_none());
    }

    #[test]
    fn live_blog_scheduler_debounces_and_queues_explicit_apply_while_busy() {
        use super::*;
        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        let id = tab.id;
        let text = &mut tab.import_export;
        text.refresh_from_graph(&tab.graph_state);
        text.set_bloq_buffer("BLOG 1.0\n0: ZXZ [0,0,0]\n".into());
        let mut jobs = EditorJobs::default();
        schedule_live_blog(&mut jobs, &mut tabs, false);
        assert!(jobs.live_blog.is_none());
        schedule_live_blog(&mut jobs, &mut tabs, true);
        assert!(jobs.live_blog.is_some());
        let tab = tabs.active_mut();
        tab.graph_state.pending_branch_arm = Some(crate::resources::PendingBranchArm {
            name: "b0".into(),
            arm: bloq_graph::BranchArm::try_from_blocks([(IVec3::Z, "ZXZ")]).unwrap(),
            captured_true: false,
        });
        tab.graph_state.commit();
        let text = &mut tab.import_export;
        text.set_bloq_buffer("BLOG 1.0\n0: XZZ [0,0,0]\n".into());
        text.sync_conflict = true;
        schedule_live_blog(&mut jobs, &mut tabs, true);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let done = loop {
            if let Some(done) = poll_task(&mut jobs.live_blog) {
                break done;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert_eq!(done.request.tab, id);
        assert_ne!(
            done.request.text_revision,
            tabs.active().import_export.bloq_revision
        );
        // The choice made during the first task survives until this revision schedules.
        schedule_live_blog(&mut jobs, &mut tabs, false);
        assert!(jobs.live_blog.is_some());
    }

    use super::{
        CompileJobResult, CompileProgress, CompiledDownload, DetsliceJobResult, EditorJobs,
        ParseBlogJobResult, ParsedBlog, ValidationJobResult, ValidationOutcome,
        apply_parse_blog_result_to_tab, apply_validation_outcome, decode_imported_blog_file,
        finalize_compile_result, parse_blog_for_editor, request_concurrent_ops, request_detslice,
        schedule_stabilizers_job, validate_graph_for_editor,
    };
    use crate::components::GraphElement;
    use crate::resources::{
        BloqViewerState, CompileExecutionState, CompileUiState, DetsliceData, EditorState,
        EditorTabId, EditorTabs, GraphState, Notifications, SliceVisibility, ToastLevel,
    };
    use crate::systems::ui::circuit_viewer::LazyToggle;
    use bevy::tasks::{AsyncComputeTaskPool, TaskPool, futures_lite::future};
    use bloq_compile::CompileStage;
    use bloq_graph::{
        Block, BlockGraph, BlockKind, CubeKind, Direction, GalleryItem, Pipe, StabilizerGenerator,
    };
    use bloq_ir::Bloq;
    use glam::ivec3;
    use std::sync::Arc;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn cancelling_an_active_or_background_compile_stops_work_and_allows_a_fresh_request() {
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        for background in [false, true] {
            let mut tabs = EditorTabs::default();
            let target = tabs.active().id;
            tabs.active_mut().compile_ui.mark_compile_pending();
            tabs.active_mut().circuit_viewer.begin_compile(0);
            if background {
                tabs.open_empty();
            }
            let progress = CompileProgress::new(target, 0);
            let cancellation = progress.cancellation.clone();
            let (started, ready) = std::sync::mpsc::channel();
            let (resume, resumed) = std::sync::mpsc::channel();
            let (finished, stopped) = std::sync::mpsc::channel();
            let worker_token = cancellation.clone();
            let mut jobs = EditorJobs {
                progress: Some(progress),
                compile: Some(pool.spawn(async move {
                    let result = worker_token.run(|| {
                        started.send(()).unwrap();
                        resumed.recv().unwrap();
                        worker_token.check()?;
                        Ok(CompiledDownload::empty())
                    });
                    finished
                        .send(result.as_ref().is_err_and(super::is_cancellation))
                        .unwrap();
                    CompileJobResult {
                        tab_id: target,
                        revision: 0,
                        result,
                    }
                })),
                validation: Some(pool.spawn(std::future::pending())),
                ..Default::default()
            };
            ready.recv().unwrap();
            let mut notifications = Notifications::default();
            super::cancel_editor_compilation(&mut jobs, target, &mut tabs, &mut notifications);
            resume.send(()).unwrap();
            assert!(stopped.recv().unwrap());
            assert!(cancellation.is_cancelled());
            assert!(!jobs.compilation_running());
            assert!(jobs.validation_running(), "unrelated jobs are retained");
            let tab = tabs.tab(target).unwrap();
            assert_eq!(
                tab.compile_ui.compile_state,
                CompileExecutionState::Cancelled
            );
            assert!(tab.circuit_viewer.pending_revision.is_none());
            if background {
                assert_eq!(
                    tabs.active().compile_ui.compile_state,
                    CompileExecutionState::Idle
                );
            }
            assert!(
                notifications
                    .toasts
                    .iter()
                    .all(|toast| toast.level != ToastLevel::Error)
            );
            let graph = GraphState {
                graph: GalleryItem::CNOT.build(),
                ..Default::default()
            };
            let tab = tabs.active_mut();
            super::schedule_viewer_compile_job(
                &mut jobs,
                tab.id,
                &graph,
                &mut tab.circuit_viewer,
                &mut notifications,
                tab.compile_ui.build_request().unwrap(),
            );
            assert!(!jobs.progress.as_ref().unwrap().cancellation.is_cancelled());
            let done = future::block_on(jobs.viewer_compile.take().unwrap());
            assert!(done.result.is_ok(), "the next request uses a fresh token");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn stale_compile_sources_modes_and_closed_tabs_cancel_their_own_request() {
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        for reason in ["revision", "mode", "closed"] {
            let mut tabs = EditorTabs::default();
            let target = tabs.active().id;
            let progress = CompileProgress::new(target, 0);
            let token = progress.cancellation.clone();
            let mut jobs = EditorJobs {
                progress: Some(progress),
                viewer_compile: Some(pool.spawn(std::future::pending())),
                ..Default::default()
            };
            let tab = tabs.active_mut();
            tab.circuit_viewer.begin_compile(0);
            tab.editor_state.mode = crate::resources::EditorMode::Bloq;
            match reason {
                "revision" => tab.graph_state.revision = 1,
                "mode" => tab.editor_state.mode = crate::resources::EditorMode::View,
                _ => tabs.close(target),
            }
            super::cancel_invalidated_compilation(
                &mut jobs,
                &mut tabs,
                &mut Notifications::default(),
            );
            assert!(token.is_cancelled(), "{reason}");
            assert!(!jobs.compilation_running());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn zx_cancellation_releases_changed_revision_mode_seed_and_closed_views() {
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        for reason in ["revision", "mode", "seed", "closed"] {
            let mut tabs = EditorTabs::default();
            let target = tabs.active().id;
            let tab = tabs.active_mut();
            let viewer = &mut tab.zx_viewer;
            viewer.open = true;
            viewer.set_simplified(true);
            let mut key = viewer.view_key(0);
            if reason == "revision" {
                tab.graph_state.revision = 1;
            }
            if reason == "mode" {
                viewer.set_simplified(false);
            }
            if reason == "seed" {
                key.2 = 1;
            }
            if reason == "closed" {
                viewer.open = false;
            }
            let token = bloq_graph::CancellationToken::new();
            let mut jobs = EditorJobs {
                zx_request: Some((target, key, token.clone())),
                zx_simplification: Some(pool.spawn(std::future::pending())),
                progress: Some(CompileProgress::new(target, 0)),
                compile: Some(pool.spawn(std::future::pending())),
                ..Default::default()
            };
            super::cancel_invalidated_zx(&mut jobs, &tabs);
            assert!(token.is_cancelled(), "{reason}");
            assert!(!jobs.zx_simplification_running());
            assert!(
                jobs.compilation_running(),
                "ZX cancellation preserves compilation"
            );
            super::schedule_zx_simplification(
                &mut jobs,
                target,
                &GraphState {
                    graph: GalleryItem::CNOT.build(),
                    ..Default::default()
                },
                (0, true, 0),
            )
            .unwrap();
            let done = future::block_on(jobs.zx_simplification.take().unwrap());
            assert!(done.result.is_ok(), "a fresh simplification succeeds");
        }
    }

    #[test]
    fn typed_cancellation_is_displayed_without_a_semantic_error() {
        let mut ui = CompileUiState::default();
        ui.mark_compile_pending();
        let mut viewer = BloqViewerState::default();
        viewer.begin_compile(0);
        let mut notifications = Notifications::default();
        finalize_compile_result(
            CompileJobResult {
                tab_id: EditorTabId::new(1),
                revision: 0,
                result: Err(bloq_graph::ComputationCancelled.into()),
            },
            0,
            &mut ui,
            &mut notifications,
        );
        super::finalize_viewer_compile_result(
            super::ViewerCompileJobResult {
                tab_id: EditorTabId::new(1),
                revision: 0,
                result: Err(bloq_graph::ComputationCancelled.into()),
            },
            0,
            &mut viewer,
            &mut notifications,
        );
        assert_eq!(ui.compile_state, CompileExecutionState::Cancelled);
        assert!(viewer.pending_revision.is_none());
        assert!(viewer.last_error.is_none());
        assert!(
            notifications
                .toasts
                .iter()
                .all(|toast| toast.level != ToastLevel::Error)
        );
    }

    #[test]
    fn zx_results_return_to_the_requesting_tab_and_ignore_closed_tabs() {
        for background in [false, true] {
            let mut tabs = EditorTabs::default();
            let target = tabs.active().id;
            let viewer = &mut tabs.active_mut().zx_viewer;
            viewer.open = true;
            viewer.set_simplified(true);
            let key = viewer.view_key(0);
            if background {
                tabs.open_empty();
            }
            let result = || super::ZxSimplificationResult {
                tab_id: target,
                key,
                result: Err(color_eyre::eyre::eyre!("current failure")),
            };
            assert!(super::apply_zx_simplification_result(result(), &mut tabs,));
            if background {
                tabs.close(target);
            } else {
                tabs.active_mut().zx_viewer.open = false;
            }
            assert!(!super::apply_zx_simplification_result(result(), &mut tabs,));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn zx_simplification_keeps_only_one_native_job_in_flight() {
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let mut jobs = EditorJobs {
            zx_simplification: Some(pool.spawn(async {
                super::ZxSimplificationResult {
                    tab_id: EditorTabId::new(1),
                    key: (0, true, 0),
                    result: Err(color_eyre::eyre::eyre!("existing job")),
                }
            })),
            ..Default::default()
        };
        super::schedule_zx_simplification(
            &mut jobs,
            EditorTabId::new(2),
            &GraphState::default(),
            (0, true, 1),
        )
        .unwrap();
        let done = future::block_on(jobs.zx_simplification.take().unwrap());
        assert_eq!(done.tab_id, EditorTabId::new(1));
        assert!(matches!(done.result, Err(ref error) if error.to_string() == "existing job"));
    }

    #[test]
    fn unfinished_branch_capture_blocks_export_and_viewer_compilation() {
        use crate::resources::PendingBranchArm;

        let mut graph_state = GraphState {
            graph: GalleryItem::CNOT.build(),
            pending_branch_arm: Some(PendingBranchArm {
                name: "draft".into(),
                captured_true: false,
                arm: bloq_graph::BranchArm::new(vec![], vec![]),
            }),
            ..Default::default()
        };
        let mut jobs = EditorJobs::default();
        let mut compile_ui = CompileUiState::default();
        let mut viewer = BloqViewerState::default();
        let mut notifications = Notifications::default();
        let tab = EditorTabId::new(1);
        let request = compile_ui.build_request().unwrap();
        // No task pool/Worker is initialized: incomplete documents must stop
        // before either platform launches work or marks a result pending.
        super::schedule_compile_job(
            &mut jobs,
            tab,
            &graph_state,
            &mut compile_ui,
            &mut notifications,
            request,
        );
        super::start_viewer_compile(
            &mut jobs,
            tab,
            &graph_state,
            &compile_ui,
            &mut viewer,
            &mut notifications,
        );
        assert!(!jobs.compilation_running());
        assert!(viewer.pending_revision.is_none());
        assert!(notifications.contains_message("Finish or cancel the captured branch arm first"));
        graph_state.pending_branch_arm = None;
        assert!(super::accept_compile_request(
            &jobs,
            &graph_state,
            &mut notifications
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn native_jobs_execute_on_a_worker_thread() {
        let caller = std::thread::current().id();
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let job = pool.spawn(async { std::thread::current().id() });
        assert_ne!(
            future::block_on(job),
            caller,
            "CPU jobs must not run on the editor thread"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn compile_progress_tracks_stage_and_only_its_source_revision() {
        let tab = EditorTabId::new(1);
        let other_tab = EditorTabId::new(2);
        let progress = CompileProgress::new(tab, 7);
        let (finish, wait) = std::sync::mpsc::channel();
        let mut jobs = EditorJobs {
            compile: Some(
                AsyncComputeTaskPool::get_or_init(TaskPool::new).spawn(async move {
                    wait.recv().unwrap();
                    CompileJobResult {
                        tab_id: tab,
                        revision: 7,
                        result: Ok(CompiledDownload::empty()),
                    }
                }),
            ),
            progress: Some(progress.clone()),
            ..Default::default()
        };
        (progress.observer())(CompileStage::Readouts);
        assert_eq!(
            jobs.compilation_progress(tab, 7).unwrap().0,
            "Lowering readouts"
        );
        assert!(jobs.compilation_progress(other_tab, 7).is_none());
        assert!(jobs.compilation_progress(tab, 8).is_none());
        let (download, viewer) = jobs.poll_compilation();
        assert!(download.is_none() && viewer.is_none());
        assert!(jobs.compilation_progress(tab, 7).is_some());

        finish.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            let (download, viewer) = jobs.poll_compilation();
            assert!(viewer.is_none());
            if let Some(download) = download {
                assert_eq!(download.tab_id, tab);
                assert_eq!(download.revision, 7);
                break;
            }
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(jobs.compilation_progress(tab, 7).is_none());
        assert!(!jobs.compilation_running());
    }

    #[test]
    fn stabilizer_result_requires_the_requested_layer_and_view_scope() {
        use crate::resources::EditorMode;

        let mut graph = GraphState::default();
        for (mode, layer_only, layer) in [
            (EditorMode::View, true, 5),
            (EditorMode::View, false, 4),
            (EditorMode::Edit, true, 4),
            (EditorMode::View, true, 4),
        ] {
            let mut editor = EditorState {
                mode,
                view_current_layer_only: layer_only,
                plane_height: layer,
                ..Default::default()
            };
            let outcome = super::apply_stabilizers_outcome(
                &mut editor,
                &mut graph,
                super::StabilizersJobResult {
                    tab_id: EditorTabId::new(1),
                    revision: 0,
                    layer: Some(4),
                    result: Ok(Vec::new()),
                },
            );
            assert_eq!(
                matches!(outcome, super::StabilizersOutcome::Computed(0)),
                mode == EditorMode::View && layer_only && layer == 4,
            );
        }
    }

    /// The panel rejects exactly what the compiler rejects. Before this
    /// deferred to `CompileConfig::is_valid_distance`, `d = 4` and `d = 1000`
    /// were accepted here and failed asynchronously from a background job.
    #[test]
    fn build_request_accepts_only_compilable_distances() {
        let request_for = |input: &str| {
            CompileUiState {
                code_distance_input: input.to_string(),
                ..Default::default()
            }
            .build_request()
            .map(|request| request.code_distance)
        };

        assert_eq!(request_for(" 3 "), Ok(3));
        assert_eq!(request_for("255"), Ok(255));
        for rejected in ["", "d", "0", "1", "2", "4", "256", "1000"] {
            assert!(
                request_for(rejected).is_err(),
                "distance {rejected:?} must not reach a compile job"
            );
        }
    }

    fn run_stabilizers_job(graph: BlockGraph) -> Vec<StabilizerGenerator> {
        run_stabilizers_job_for_state(GraphState {
            graph,
            revision: 1,
            ..Default::default()
        })
    }

    fn run_stabilizers_job_for_state(graph_state: GraphState) -> Vec<StabilizerGenerator> {
        let _ = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let mut jobs = EditorJobs::default();
        let mut notifications = Notifications::default();

        schedule_stabilizers_job(
            &mut jobs,
            EditorTabId::new(1),
            &graph_state,
            false,
            0,
            &mut notifications,
        );

        let done = future::block_on(async {
            loop {
                if let Some(done) = jobs.poll_stabilizers_for_test() {
                    break done;
                }
                future::yield_now().await;
            }
        });

        done.result.expect("stabilizers should compute")
    }

    #[test]
    fn imported_blog_file_uses_stem_and_requires_utf8() {
        let file =
            decode_imported_blog_file("bell.blog", b"BLOG 1.0".to_vec()).expect("valid BLOG file");

        assert_eq!(file.title.as_deref(), Some("bell"));
        assert_eq!(file.buffer, "BLOG 1.0");
        assert!(decode_imported_blog_file("bad.blog", vec![0xff]).is_err());
    }

    #[test]
    fn editor_parser_keeps_module_ownership_for_resolved_graphs() {
        let source = crate::utils::one_bit_adder_fixture().to_blog_text();
        let parsed = parse_blog_for_editor(&source).expect("resolved modular BLOG loads");

        assert_eq!(
            crate::resources::ModuleViewState::from_graph(&parsed.source_graph, &parsed.graph)
                .unwrap()
                .modules()
                .iter()
                .map(|module| module.name.as_str())
                .collect::<Vec<_>>(),
            ["And", "Maj", "Uma"]
        );
        assert!(!parsed.graph.is_empty());
    }

    #[test]
    fn editor_parser_keeps_root_geometry_without_module_highlights() {
        let source = GalleryItem::BellState.build().to_blog_text();
        let parsed = parse_blog_for_editor(&source).expect("root-only BLOG loads");
        assert!(
            crate::resources::ModuleViewState::from_graph(&parsed.source_graph, &parsed.graph,)
                .is_none()
        );
        assert_eq!(parsed.source_graph.root().name, "main");
        assert!(!parsed.graph.is_empty());
    }

    fn stabilizer_signatures(stabilizers: &[StabilizerGenerator]) -> Vec<String> {
        let mut signatures: Vec<String> = stabilizers
            .iter()
            .map(|generator| {
                format!(
                    "{}|measurement={}",
                    generator.stabilizer.paulis,
                    generator.is_measurement()
                )
            })
            .collect();
        signatures.sort();
        signatures
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn request_detslice_while_job_busy_keeps_pending_intent() {
        let _ = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let pool = AsyncComputeTaskPool::get();
        let mut jobs = EditorJobs {
            detslice: Some(pool.spawn(async {
                DetsliceJobResult {
                    tab_id: EditorTabId::new(99),
                    generation: 1,
                    result: DetsliceData::default(),
                }
            })),
            ..Default::default()
        };
        let mut viewer = BloqViewerState {
            program: Some(Arc::new(Bloq::new())),
            compile_revision: Some(2),
            code_distance: Some(3),
            compile_config: Some(bloq_compile::CompileConfig::default()),
            ..Default::default()
        };
        let mut notifications = Notifications::default();

        request_detslice(
            &mut jobs,
            EditorTabId::new(1),
            &mut viewer,
            &mut notifications,
            SliceVisibility {
                detectors: true,
                observables: false,
            },
        );

        assert_eq!(
            viewer.detslice_pending,
            Some(SliceVisibility {
                detectors: true,
                observables: false,
            })
        );
        assert!(!viewer.slice_visibility.any());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn rejected_viewer_pins_keep_the_current_view_and_stale_views_cannot_pin() {
        let _ = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let original = Arc::new(
            Bloq::from_text("BLOQIR 2\ngraph {\n n0 compute 0 from selector choice\n}\n").unwrap(),
        );
        let mut viewer = BloqViewerState {
            program: Some(original.clone()),
            source_program: Some(original.clone()),
            compile_revision: Some(7),
            compile_generation: 1,
            code_distance: Some(3),
            compile_config: Some(bloq_compile::CompileConfig::default()),
            compile_duration: Some(Default::default()),
            ..Default::default()
        };
        let mut jobs = EditorJobs::default();
        let mut notifications = Notifications::default();
        let pins = std::collections::BTreeMap::from([("choice".to_owned(), true)]);
        super::request_viewer_branch_pins(
            &mut jobs,
            EditorTabId::new(1),
            7,
            &mut viewer,
            &mut notifications,
            Some(pins),
        );
        assert_eq!(viewer.pending_revision, Some(7));
        let done = future::block_on(jobs.viewer_compile.take().unwrap());
        assert!(matches!(
            done.result
                .as_ref()
                .unwrap_err()
                .downcast_ref::<bloq_ir::MembershipPinError>(),
            Some(bloq_ir::MembershipPinError::UnreachableAssignment)
        ));
        super::finalize_viewer_compile_result(done, 7, &mut viewer, &mut notifications);
        assert!(Arc::ptr_eq(viewer.program.as_ref().unwrap(), &original));
        assert_eq!(viewer.compile_generation, 1);
        assert!(viewer.branch_pins.is_none());
        assert!(viewer.pending_revision.is_none());
        assert!(viewer.last_error.is_some());
        super::request_viewer_branch_pins(
            &mut jobs,
            EditorTabId::new(1),
            8,
            &mut viewer,
            &mut notifications,
            None,
        );
        assert!(jobs.viewer_compile.is_none());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn browser_recompile_rebuilds_concurrent_ops_for_the_background_viewer() {
        let mut tabs = EditorTabs::default();
        let mut notifications = Notifications::default();
        let owner = tabs.active_mut();
        let tab_id = owner.id;
        let revision = owner.graph_state.revision;
        let compile = || {
            super::compile_graph_for_viewer(
                &GalleryItem::CNOT.build(),
                &super::CompileRequest {
                    code_distance: 3,
                    format: super::CompileOutputFormat::Stim,
                    prepare_t_with_mpps: false,
                },
            )
        };
        owner
            .circuit_viewer
            .finish_compile(revision, compile().unwrap());
        super::compute_concurrent_ops_now(tab_id, &mut owner.circuit_viewer, &mut notifications);
        assert_eq!(owner.circuit_viewer.concurrent_ops_toggle(), LazyToggle::On);
        owner.circuit_viewer.begin_compile(revision);
        tabs.open_empty();
        let done = super::ViewerCompileJobResult {
            tab_id,
            revision,
            result: compile(),
        };
        super::apply_viewer_compile_result_to_tab(&mut tabs, done, &mut notifications);
        let toggle = |tabs: &EditorTabs| {
            tabs.tab(tab_id)
                .unwrap()
                .circuit_viewer
                .concurrent_ops_toggle()
        };
        assert_eq!(toggle(&tabs), LazyToggle::Pending);
        super::compute_pending_concurrent_ops_now(&mut tabs, &mut notifications);
        assert_eq!(toggle(&tabs), LazyToggle::On);
        assert_eq!(
            tabs.active().circuit_viewer.concurrent_ops_toggle(),
            LazyToggle::Absent
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn first_concurrent_ops_toggle_starts_background_job() {
        let _ = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let mut jobs = EditorJobs::default();
        let mut viewer = BloqViewerState {
            program: Some(Arc::new(Bloq::new())),
            compile_revision: Some(1),
            code_distance: Some(3),
            ..Default::default()
        };

        request_concurrent_ops(
            &mut jobs,
            EditorTabId::new(1),
            &mut viewer,
            &mut Notifications::default(),
            true,
        );

        assert_eq!(viewer.concurrent_ops_toggle(), LazyToggle::Pending);
        assert!(jobs.concurrent_ops.is_some());
    }

    #[test]
    fn replacement_can_install_transformed_selection_before_sync() {
        let mut tabs = EditorTabs::default();
        let tab = tabs.active_mut();
        tab.graph_state
            .graph
            .add_block(Block::new(ivec3(0, 0, 0), BlockKind::Cube(CubeKind::ZXZ)));
        tab.editor_state
            .select_element(GraphElement::Block(ivec3(0, 0, 0)), false);

        let mut next_graph = BlockGraph::new();
        next_graph.add_block(Block::new(ivec3(1, 0, 0), BlockKind::Cube(CubeKind::ZXZ)));
        tab.replace_graph_and_select(next_graph, [GraphElement::Block(ivec3(1, 0, 0))]);

        assert!(
            tab.editor_state
                .is_selected(GraphElement::Block(ivec3(1, 0, 0)))
        );
        assert_eq!(tab.editor_state.selection_count(), 1);
    }

    #[test]
    fn stale_viewer_compile_failure_is_discarded_before_finalization() {
        let mut viewer = BloqViewerState::default();
        viewer.begin_compile(3);
        let mut notifications = Notifications::default();

        super::finalize_viewer_compile_result(
            super::ViewerCompileJobResult {
                tab_id: EditorTabId::new(1),
                revision: 3,
                result: Err(color_eyre::eyre::eyre!("older source failure")),
            },
            4,
            &mut viewer,
            &mut notifications,
        );

        assert!(viewer.pending_revision.is_none());
        assert!(viewer.last_error.is_none());
        assert_eq!(notifications.toasts.len(), 1);
        assert_eq!(notifications.toasts[0].level, ToastLevel::Warn);
        assert!(notifications.toasts[0].message.contains("stale"));
    }

    #[test]
    fn stale_compile_download_result_is_discarded_before_finalization() {
        let mut compile_ui = CompileUiState::default();
        compile_ui.mark_compile_pending();
        let mut notifications = Notifications::default();

        finalize_compile_result(
            CompileJobResult {
                tab_id: EditorTabId::new(1),
                revision: 3,
                result: Ok(CompiledDownload::empty()),
            },
            4,
            &mut compile_ui,
            &mut notifications,
        );

        assert_eq!(compile_ui.compile_state, CompileExecutionState::Cancelled);
        assert!(compile_ui.compile_message.contains("older graph revision"));
        assert_eq!(notifications.toasts.len(), 1);
        assert_eq!(notifications.toasts[0].level, ToastLevel::Warn);
        assert!(notifications.toasts[0].message.contains("stale"));
    }

    #[test]
    fn active_blog_load_resets_attribute_editor_and_undo_restores_capture() {
        use crate::resources::PendingBranchArm;
        use bevy::prelude::*;
        let pool = AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let mut app = App::new();
        app.init_resource::<EditorJobs>()
            .init_resource::<EditorTabs>()
            .init_resource::<Notifications>()
            .init_resource::<super::UiIntentBuffer>()
            .add_systems(Update, super::poll_editor_jobs_system);
        app.world_mut()
            .spawn((super::EditorCamera, Transform::default()));
        {
            let target = &mut app.tab_mut().target_state;
            target.open_window = true;
            target.pipe_hadamard_buffer = true;
        }
        {
            let state = &mut app.tab_mut().graph_state;
            state
                .graph
                .add_block(Block::new(IVec3::ZERO, BlockKind::Cube(CubeKind::ZXZ)));
            state.pending_branch_arm = Some(PendingBranchArm {
                name: "b0".into(),
                captured_true: false,
                arm: bloq_graph::BranchArm::new(
                    vec![Block::new(IVec3::Z, BlockKind::Cube(CubeKind::ZXZ))],
                    vec![Pipe::new(IVec3::ZERO, Direction::ZPLUS)],
                ),
            });
            state.commit();
        }
        let revision = app.tab().graph_state.revision;
        let tab_id = app.world().resource::<EditorTabs>().active().id;
        let mut loaded = BlockGraph::new();
        loaded.add_block(Block::new(IVec3::X, BlockKind::Cube(CubeKind::XZZ)));
        app.world_mut().resource_mut::<EditorJobs>().parse_blog = Some(pool.spawn(async move {
            ParseBlogJobResult {
                tab_id,
                revision,
                source: String::new(),
                title: None,
                result: Ok(ParsedBlog {
                    source_graph: loaded.clone().with_inferred_interface().unwrap(),
                    graph: loaded,
                }),
            }
        }));
        future::block_on(async {
            loop {
                app.update();
                if app.world().resource::<EditorJobs>().parse_blog.is_none() {
                    break;
                }
                future::yield_now().await;
            }
        });
        let target = &app.tab().target_state;
        assert!(!target.open_window);
        assert!(!target.pipe_hadamard_buffer);
        let state = &mut app.tab_mut().graph_state;
        assert!(state.pending_branch_arm.is_none());
        assert!(state.graph.has_block_at(IVec3::X));
        state.undo();
        assert!(state.pending_branch_arm.is_some());
        assert!(state.graph.has_block_at(IVec3::ZERO));
    }

    #[test]
    fn background_blog_parse_clears_placement_even_when_the_start_survives() {
        let mut tabs = EditorTabs::default();
        let tab_id = tabs.active().id;
        let tab = tabs.active_mut();
        let start = ivec3(0, 0, 0);
        tab.graph_state
            .graph
            .add_block(Block::new(start, BlockKind::Cube(CubeKind::ZXZ)));
        tab.graph_state.commit();
        let revision = tab.graph_state.revision;
        tab.editor_state.pipe_start = Some(start);
        tab.editor_state.walking_start = Some(ivec3(0, 1, 0));
        tab.editor_state.hovered_element = Some(GraphElement::Block(start));
        tab.target_state.open_window = true;
        tab.target_state.target = Some(GraphElement::Block(start));
        tab.target_state.pipe_hadamard_buffer = true;
        let background = tabs.add_empty_tab();
        tabs.switch_to(background);
        let mut parsed = BlockGraph::new();
        parsed.add_block(Block::new(start, BlockKind::Cube(CubeKind::XZZ)));

        apply_parse_blog_result_to_tab(
            &mut tabs,
            ParseBlogJobResult {
                tab_id,
                revision,
                source: String::new(),
                title: None,
                result: Ok(ParsedBlog {
                    source_graph: parsed.clone().with_inferred_interface().unwrap(),
                    graph: parsed,
                }),
            },
            &mut Notifications::default(),
        );

        tabs.switch_to(tab_id);
        let tab = tabs.active_mut();
        assert_eq!(
            tab.graph_state.graph.get_block(start).unwrap().kind(),
            BlockKind::Cube(CubeKind::XZZ)
        );
        assert!(tab.editor_state.pipe_start.is_none());
        assert!(tab.editor_state.walking_start.is_none());
        assert!(tab.editor_state.hovered_element.is_none());
        assert!(!tab.target_state.open_window);
        assert!(tab.target_state.target.is_none());
        assert!(!tab.target_state.pipe_hadamard_buffer);
        assert!(tab.graph_state.source_graph.is_some());
        tab.graph_state.undo();
        assert_eq!(
            tab.graph_state.graph.get_block(start).unwrap().kind(),
            BlockKind::Cube(CubeKind::ZXZ)
        );
    }

    #[test]
    fn stale_blog_parse_result_does_not_replace_edited_graph() {
        let mut tabs = EditorTabs::default();
        let tab_id = tabs.active().id;
        let tab = tabs.active_mut();
        tab.graph_state
            .graph
            .add_block(Block::new(ivec3(0, 0, 0), BlockKind::Cube(CubeKind::ZXZ)));
        tab.graph_state.commit();
        let mut parsed = BlockGraph::new();
        parsed.add_block(Block::new(ivec3(1, 0, 0), BlockKind::Cube(CubeKind::XZZ)));
        let mut notifications = Notifications::default();

        apply_parse_blog_result_to_tab(
            &mut tabs,
            ParseBlogJobResult {
                tab_id,
                revision: 0,
                source: String::new(),
                title: None,
                result: Ok(ParsedBlog {
                    source_graph: parsed.clone().with_inferred_interface().unwrap(),
                    graph: parsed,
                }),
            },
            &mut notifications,
        );

        assert!(
            tabs.active()
                .graph_state
                .graph
                .get_block(ivec3(0, 0, 0))
                .is_some()
        );
        assert!(notifications.toasts[0].message.contains("stale"));
    }

    #[test]
    fn newer_blog_draft_discards_parse_result_at_same_graph_revision() {
        let mut tabs = EditorTabs::default();
        let tab_id = tabs.active().id;
        tabs.active_mut().import_export.bloq_buffer = "newer draft".to_string();
        let mut parsed = BlockGraph::new();
        parsed.add_block(Block::new(ivec3(1, 0, 0), BlockKind::Cube(CubeKind::XZZ)));
        let mut notifications = Notifications::default();

        apply_parse_blog_result_to_tab(
            &mut tabs,
            ParseBlogJobResult {
                tab_id,
                revision: 0,
                source: "older draft".to_string(),
                title: None,
                result: Ok(ParsedBlog {
                    source_graph: parsed.clone().with_inferred_interface().unwrap(),
                    graph: parsed,
                }),
            },
            &mut notifications,
        );

        assert!(tabs.active().graph_state.graph.is_empty());
        assert!(notifications.toasts[0].message.contains("stale"));
    }

    #[test]
    fn schedule_stabilizers_job_projects_displayed_ccz_arms() {
        let mut graph = GalleryItem::CCZGateTeleport.build().flatten().unwrap();
        graph.set_shown_branch_arm("b0", false).unwrap();
        let assignments = graph
            .branch_definitions()
            .iter()
            .map(|branch| (branch.target, branch.shown_true()))
            .collect::<Vec<_>>();
        let expected = graph
            .planned_surfaces(&assignments, bloq_graph::ModuleCertificationLimits::DEFAULT)
            .unwrap();
        let shown = graph.project_branches(assignments).unwrap();
        let actual = run_stabilizers_job(graph);

        assert_eq!(
            stabilizer_signatures(&actual),
            stabilizer_signatures(&expected)
        );
        for generator in &actual {
            bloq_viz::stabilizer_as_gltf_data(generator, &shown, 2.0)
                .expect("the planned surface fits the displayed arm");
        }
    }

    #[test]
    fn compile_warnings_reach_downloads_and_the_viewer_notification_log() {
        use crate::resources::{CompileOutputFormat, CompileRequest};
        let source =
            BlockGraph::from_text("BLOG 1.0\n0: ZXZ [0,0,0]\n1: X [0,0,1]\n0 -> 1\n").unwrap();
        let request = CompileRequest {
            code_distance: 11,
            format: CompileOutputFormat::IrBinary,
            prepare_t_with_mpps: true,
        };
        let tab_id = EditorTabId::new(1);
        let download = super::compilation::compile_downloads(
            &source,
            &request,
            &CompileProgress::new(tab_id, 0),
        )
        .unwrap();
        let output = super::compilation::compile_graph_for_viewer(&source, &request).unwrap();
        assert_eq!(output.warnings, download.warnings);
        let mut notifications = Notifications::default();
        super::finalize_viewer_compile_result(
            super::ViewerCompileJobResult {
                tab_id,
                revision: 0,
                result: Ok(output),
            },
            0,
            &mut BloqViewerState::default(),
            &mut notifications,
        );
        assert!(notifications.contains_message(&download.warnings[0]));
    }

    #[test]
    fn validation_checks_the_authored_hierarchy_and_refuses_captured_arms() {
        AsyncComputeTaskPool::get_or_init(TaskPool::new);
        let mut source = GalleryItem::ThreeBitAdder.build();
        let mut graph = GraphState {
            graph: source.flatten().unwrap(),
            source_graph: Some(Arc::new(source.clone())),
            ..Default::default()
        };
        let mut jobs = EditorJobs::default();
        let mut ui = CompileUiState::default();
        let mut notifications = Notifications::default();
        let tab = EditorTabId::new(1);
        let mut validate = |graph: &GraphState| {
            super::schedule_validate_graph_job(&mut jobs, tab, graph, &mut ui, &mut notifications);
            jobs.validation.take().map(future::block_on)
        };
        let preview = validate(&graph).unwrap().result.unwrap();
        assert!(preview.instances.is_empty());
        assert_eq!(preview.to_blog_text(), graph.graph.to_blog_text());
        source.instances[0].definition = "missing_definition".into();
        graph.source_graph = Some(Arc::new(source));
        let error = validate(&graph).unwrap().result.unwrap_err();
        assert!(
            format!("{error:#}").contains("missing_definition"),
            "{error:#}"
        );
        graph.pending_branch_arm = Some(crate::resources::PendingBranchArm {
            name: "captured".into(),
            captured_true: true,
            arm: bloq_graph::BranchArm::new(Vec::new(), Vec::new()),
        });
        assert!(validate(&graph).is_none());
        assert!(notifications.contains_message("Finish or cancel the captured branch arm first"));
    }

    #[test]
    fn validation_installs_derived_action_surfaces_for_its_revision() {
        let mut graph_state = GraphState {
            graph: GalleryItem::T.build().flatten().unwrap(),
            ..Default::default()
        };
        let actions = graph_state.graph.actions();
        graph_state.graph.set_actions_lenient(actions).unwrap();
        assert!(!graph_state.graph.action_graph().is_analyzed());
        let graph = validate_graph_for_editor(
            graph_state.resolved_graph().unwrap(),
            graph_state.graph.clone(),
        )
        .unwrap();
        let mut compile_ui = CompileUiState::default();

        assert!(matches!(
            apply_validation_outcome(
                &mut compile_ui,
                &mut graph_state,
                ValidationJobResult {
                    tab_id: EditorTabId::new(1),
                    revision: 0,
                    result: Ok(graph),
                },
            ),
            ValidationOutcome::Passed
        ));
        assert!(
            graph_state
                .graph
                .action_graph()
                .ordered_nodes()
                .filter(|node| matches!(node.action, bloq_graph::Action::Measure { .. }))
                .all(|node| node.measurement_stabilizer.is_some())
        );
    }
}
