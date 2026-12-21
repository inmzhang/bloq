//! Embed the glTF scene and its interactive controls into a standalone page.

use std::sync::Arc;

use base64::{Engine as _, prelude::BASE64_STANDARD};
use gltf_json::Root;

use super::{GltfData, ModuleFaceRanges, ModuleMaterial};
use crate::BlockGraphError;

/// Viewport background for the standalone HTML viewer.
const VIEWER_BACKGROUND: &str = "#D8E0E6";

impl GltfData {
    /// Renders an HTML page with the glTF scene embedded as a base64 data URI.
    ///
    /// Vertex colors bake the editor's diffuse response into unlit materials.
    /// Lighting stays fixed; the viewer does not relight the graph.
    /// The `model-viewer` renderer is pulled from a CDN, so the page needs
    /// network access to display; the model data itself is inlined.
    ///
    /// # Errors
    ///
    /// Returns [`BlockGraphError::GltfSerialize`] if glTF serialization fails.
    pub fn to_html_str(&self) -> Result<String, BlockGraphError> {
        self.to_html_str_with_legend("")
    }

    pub(crate) fn to_html_str_with_legend(&self, legend: &str) -> Result<String, BlockGraphError> {
        Self::model_html(&self.to_model(), legend, &[])
    }

    pub(crate) fn to_module_html_str(
        &self,
        legend: &str,
        ranges: &ModuleFaceRanges,
    ) -> Result<String, BlockGraphError> {
        let (model, toggles) = self.module_model(ranges);
        Self::model_html(&model, legend, &toggles)
    }

    fn model_html(
        model: &Root,
        legend: &str,
        toggles: &[ModuleMaterial],
    ) -> Result<String, BlockGraphError> {
        let bytes = gltf_json::serialize::to_vec(model)
            .map_err(|error| BlockGraphError::GltfSerialize(Arc::new(error)))?;
        let toggles = gltf_json::serialize::to_string(toggles)
            .map_err(|error| BlockGraphError::GltfSerialize(Arc::new(error)))?;
        let model_data_uri = format!(
            "data:model/gltf+json;base64,{}",
            BASE64_STANDARD.encode(&bytes)
        );
        Ok(format!(
            r##"<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <script id="viewer-runtime" type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/4.2.0/model-viewer.min.js" onerror="window.viewerLoadFailed = true"></script>
  <style>
    body {{ margin: 0; font: 14px system-ui, sans-serif; }}
    model-viewer {{ width: 100vw; height: 100vh; background-color: {VIEWER_BACKGROUND}; }}
    .controls {{ position: absolute; top: 12px; left: 12px; right: 12px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 12px; color: #1f2937; pointer-events: none; }}
    .controls button {{ pointer-events: auto; }}
    .module-legend {{ position: absolute; top: 56px; right: 12px; max-width: 45%; max-height: calc(100vh - 150px); overflow: auto; padding: 8px; border-radius: 4px; background: #f8fafcee; color: #1f2937; font-size: 12px; }}
    .module-legend ul {{ padding: 0; margin: 8px 0 0; list-style: none; }}
    .module-legend li {{ margin: 6px 0; overflow-wrap: anywhere; }}
    .module-legend label {{ cursor: pointer; }}
    .module-legend input {{ vertical-align: middle; margin: 0 5px 0 0; }}
    .module-legend i {{ display: inline-block; width: 10px; height: 10px; margin-right: 5px; }}
    #axes {{ position: absolute; bottom: 12px; left: 12px; width: 100px; height: 100px; pointer-events: none; visibility: hidden; }}
    #axes text {{ font: bold 13px system-ui, sans-serif; text-anchor: middle; dominant-baseline: central; paint-order: stroke; stroke: {VIEWER_BACKGROUND}; stroke-width: 3px; }}
    #status {{ position: absolute; inset: 0; display: grid; place-items: center; padding: 24px; text-align: center; color: #526070; pointer-events: none; }}
    button {{ padding: 6px 12px; border: 1px solid #94a3b2; border-radius: 4px; background: #f8fafc; color: #1f2937; cursor: pointer; }}
  </style>
</head>
<body>
  <model-viewer
    src="{}"
    alt="Block Graph 3D Model"
    camera-controls
    camera-orbit="45deg 54.7356deg auto"
    field-of-view="45deg"
    max-field-of-view="45deg"
    shadow-intensity="0"
    tone-mapping="none"
    exposure="1.0"
    interaction-prompt="none"
    touch-action="none">
  </model-viewer>
  <div id="status" role="status">Loading 3D graph…</div>
  <div class="controls">
    <button type="button" disabled aria-label="Reset graph view">Fit</button>
    <span>Drag to orbit · Right-drag to pan · Scroll to zoom</span>
  </div>
  {legend}
  <svg id="axes" viewBox="0 0 100 100" role="img" aria-label="Graph axes: X and Y are spatial, Z is time">
    <circle cx="50" cy="50" r="3" fill="#526070" />
    <g data-axis="X" stroke="#dc2626" fill="#dc2626"><line x1="50" y1="50" stroke-width="2"/><text stroke-width="0">X</text></g>
    <g data-axis="Y" stroke="#16a34a" fill="#16a34a"><line x1="50" y1="50" stroke-width="2"/><text stroke-width="0">Y</text></g>
    <g data-axis="Z" stroke="#2563eb" fill="#2563eb"><line x1="50" y1="50" stroke-width="2"/><text stroke-width="0">Z</text></g>
  </svg>
  <script>
    const viewer = document.querySelector('model-viewer');
    const fit = document.querySelector('button');
    const status = document.querySelector('#status');
    const axes = document.querySelector('#axes');
    const moduleMaterials = {toggles};
    const moduleToggles = document.querySelectorAll('.module-legend input');
    for (const toggle of moduleToggles) {{
      toggle.addEventListener('change', () => {{
        for (const [owner, index, original, highlight, alpha] of moduleMaterials) {{
          if (owner !== Number(toggle.dataset.module)) continue;
          const material = viewer.model.materials[index];
          material.pbrMetallicRoughness.setBaseColorFactor(toggle.checked ? highlight : original);
          material.setAlphaMode(toggle.checked ? 'OPAQUE' : alpha);
        }}
      }});
    }}
    const updateAxes = () => {{
      const {{theta, phi}} = viewer.getCameraOrbit();
      axes.style.visibility = 'visible';
      // Graph (x,y,z) maps to renderer (x,z,-y), just as in Bloq Editor.
      const directions = {{
        X: [Math.cos(theta), Math.sin(theta) * Math.cos(phi)],
        Y: [Math.sin(theta), -Math.cos(theta) * Math.cos(phi)],
        Z: [0, -Math.sin(phi)]
      }};
      for (const group of axes.querySelectorAll('[data-axis]')) {{
        const [x, y] = directions[group.dataset.axis];
        const line = group.querySelector('line');
        line.setAttribute('x2', 50 + 32 * x);
        line.setAttribute('y2', 50 + 32 * y);
        const label = group.querySelector('text');
        label.setAttribute('x', 50 + 43 * x);
        label.setAttribute('y', 50 + 43 * y);
      }}
    }};
    viewer.addEventListener('camera-change', updateAxes);
    const showError = () => {{ status.textContent = 'Unable to load the 3D viewer. Check your network connection.'; }};
    document.querySelector('#viewer-runtime').addEventListener('error', showError);
    if (window.viewerLoadFailed) showError();
    viewer.addEventListener('error', showError);
    viewer.addEventListener('load', () => {{
      fit.disabled = false;
      for (const toggle of moduleToggles) toggle.disabled = false;
      status.textContent = '';
      updateAxes();
    }});
    fit.addEventListener('click', () => {{
      viewer.cameraTarget = 'auto auto auto';
      viewer.cameraOrbit = '45deg 54.7356deg auto';
      viewer.fieldOfView = '45deg';
    }});
  </script>
</body>
</html>"##,
            model_data_uri
        ))
    }
}
