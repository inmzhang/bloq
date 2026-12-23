//! JavaScript entry points for the standalone module workers.

use bloq_compile::CompileConfig;
use bloq_graph::{BlockGraph, CancellationToken};
use js_sys::{Array, Reflect, Uint8Array};
use wasm_bindgen::{JsCast, JsValue, prelude::wasm_bindgen};
use web_sys::DedicatedWorkerGlobalScope;

use crate::blog;
use crate::zx::{
    SimplifiedZxView, decode_zx_worker_source, encode_zx_worker_view, simplified_zx_graph,
};

fn post_stage(name: &str) {
    let Ok(worker) = js_sys::global().dyn_into::<DedicatedWorkerGlobalScope>() else {
        return;
    };
    let message = js_sys::Object::new();
    let _ = Reflect::set(&message, &"kind".into(), &"stage".into());
    let _ = Reflect::set(&message, &"name".into(), &name.into());
    let _ = worker.post_message(&message);
}

/// Compile a BLOG program into binary IR, elapsed seconds and warnings.
///
/// # Errors
///
/// Returns a diagnostic for invalid settings, source, compilation or encoding.
#[wasm_bindgen]
pub fn compile_in_worker(
    source: &str,
    code_distance: u32,
    prepare_t_with_mpps: bool,
) -> Result<Array, JsValue> {
    let config = CompileConfig::try_new(code_distance)
        .map_err(|error| JsValue::from_str(&error.to_string()))?
        .with_prepare_t_with_mpps(prepare_t_with_mpps);
    let graph =
        BlockGraph::from_text(source).map_err(|error| JsValue::from_str(&error.to_string()))?;
    let artifacts = crate::compile_graph(
        &graph,
        config,
        |stage| post_stage(&stage.to_string()),
        CancellationToken::new(),
    )
    .map_err(|error| JsValue::from_str(&error.to_string()))?;
    post_stage("Transferring compiled program");
    let result = Array::new();
    result.push(&Uint8Array::from(artifacts.bloq.to_binary().as_slice()));
    result.push(&JsValue::from_f64(artifacts.compile_duration.as_secs_f64()));
    result.push(&serde_wasm_bindgen::to_value(&artifacts.warnings)?);
    Ok(result)
}

/// Simplify and lay out a logical ZX graph using the requested seed.
///
/// # Errors
///
/// Returns a diagnostic for invalid source data, simplification or encoding.
#[wasm_bindgen]
pub fn simplify_zx_in_worker(source: &str, seed: u64) -> Result<String, JsValue> {
    let graph = decode_zx_worker_source(source)
        .map_err(|error| JsValue::from_str(&format!("{error:#}")))?;
    post_stage("Simplifying ZX graph");
    let graph = simplified_zx_graph(&graph, seed)
        .map_err(|error| JsValue::from_str(&format!("{error:#}")))?;
    post_stage("Preparing ZX layout");
    let view = SimplifiedZxView::new(graph);
    encode_zx_worker_view(&view).map_err(|error| JsValue::from_str(&format!("{error:#}")))
}

/// Analyze a BLOG revision and send a snapshot only for a changed graph.
///
/// # Errors
///
/// Returns a diagnostic if the analysis cannot be encoded.
#[wasm_bindgen]
pub fn analyze_blog_in_worker(
    source: &str,
    revision: u64,
    baseline: Option<String>,
) -> Result<String, JsValue> {
    post_stage("Analyzing BLOG");
    let analysis = blog::analyze_live_blog_against(source, revision, baseline.as_deref());
    post_stage("Preparing BLOG result");
    blog::encode(analysis).map_err(|error| JsValue::from_str(&error))
}

/// Prepare a browser autosave for installation by the editor.
///
/// # Errors
///
/// Returns a diagnostic for malformed sessions or documents.
#[wasm_bindgen]
pub fn prepare_recovery_in_worker(json: &str) -> Result<String, JsValue> {
    crate::recovery::prepare(json).map_err(|error| JsValue::from_str(&format!("{error:#}")))
}
