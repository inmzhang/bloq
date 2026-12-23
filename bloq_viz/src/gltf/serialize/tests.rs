use super::*;
use crate::block_graph_as_gltf_data;
use crate::gltf::module_html_geometry;
use std::collections::BTreeSet;

const EPS: f32 = 1e-5;

#[test]
fn gltf_bakes_editor_lighting_without_changing_palette_opacity() {
    use gltf_json::validation::Validate;

    let mut data = GltfData::default();
    // +Y and -Y faces exercise the diagonal key and ambient-only sides.
    data.add_triangles(
        RGBA::PORT_GRAY,
        [
            [Vec3::ZERO, Vec3::Z, Vec3::X],
            [Vec3::ZERO, Vec3::X, Vec3::Z],
        ],
    );
    data.add_line(RGBA::LINE_BLACK, [[Vec3::ZERO, Vec3::X]]);
    let model = data.to_model();
    let bytes = gltf_json::serialize::to_vec(&model).unwrap();
    let model: Root = gltf_json::deserialize::from_slice(&bytes).unwrap();
    let mut errors = Vec::new();
    model.validate(&model, gltf_json::Path::new, &mut |path, error| {
        errors.push((path(), error));
    });
    assert!(errors.is_empty(), "invalid glTF: {errors:?}");
    assert!(
        model
            .extensions_required
            .iter()
            .any(|name| name == "KHR_materials_unlit")
    );
    assert!(
        model
            .materials
            .iter()
            .all(|material| { material.extensions.as_ref().unwrap().unlit.is_some() })
    );

    let primitive = &model.meshes[0].primitives[0];
    let material = &model.materials[primitive.material.unwrap().value()];
    assert_eq!(material.alpha_mode, Valid(AlphaMode::Blend));
    let [red, _, _, alpha] = material.pbr_metallic_roughness.base_color_factor.0;
    assert!((red - 0.7230551).abs() < EPS); // sRGB #DD decoded to linear.
    assert!((alpha - 89.0 / 255.0).abs() < EPS);
    let positions = &model.accessors[primitive.attributes[&Valid(Semantic::Positions)].value()];
    let colors = &model.accessors[primitive.attributes[&Valid(Semantic::Colors(0))].value()];
    assert_eq!(colors.type_, Valid(Type::Vec4));
    assert_eq!(colors.count, positions.count);
    assert_eq!(colors.count.0, 6);
    assert!(
        !model.meshes[0].primitives[1]
            .attributes
            .contains_key(&Valid(Semantic::Colors(0)))
    );

    let uri = model.buffers[0].uri.as_ref().unwrap();
    let buffer = BASE64_STANDARD
        .decode(uri.split_once(',').unwrap().1)
        .unwrap();
    let view = &model.buffer_views[colors.buffer_view.unwrap().value()];
    let start = view.byte_offset.unwrap().0 as usize;
    let end = start + view.byte_length.0 as usize;
    assert_eq!(end, buffer.len());
    let values: Vec<_> = buffer[start..end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    let exposure = 2.0_f32.powf(-9.7) / 1.2;
    let ambient = 0.4524 * EDITOR_AMBIENT_BRIGHTNESS * exposure;
    let lit = ambient + 0.3255 * EDITOR_DIRECTIONAL_ILLUMINANCE * exposure / 3.0_f32.sqrt();
    for (vertex, expected) in values
        .as_chunks::<4>()
        .0
        .iter()
        .zip([lit, lit, lit, ambient, ambient, ambient])
    {
        assert!((vertex[0] - expected).abs() < EPS);
        assert_eq!(vertex[0], vertex[1]);
        assert_eq!(vertex[1], vertex[2]);
        assert_eq!(vertex[3], 1.0); // Opacity is applied only by the material.
    }
    assert!(linear_palette(RGBA::from_hex(0x080808, 255))[0] < 0.003);
}

#[test]
fn module_faces_keep_the_shared_opaque_color_and_unlit_brightness() {
    let mut data = GltfData::default();
    data.add_triangles(RGBA::X_RED, [[Vec3::ZERO, Vec3::X, Vec3::Y]]);
    data.add_line(RGBA::LINE_BLACK, [[Vec3::ZERO, Vec3::X]]);
    let color = crate::module_color(0);
    data.color_module_faces(color);
    assert_eq!(data.triangles.keys().copied().collect::<Vec<_>>(), [color]);
    assert!(data.lines.contains_key(&RGBA::LINE_BLACK));
    let data = data.swap_yz();
    let model = data.to_model();
    let primitive = &model.meshes[0].primitives[0];
    let material = &model.materials[primitive.material.unwrap().value()];
    assert_eq!(material.alpha_mode, Valid(AlphaMode::Opaque));
    assert_eq!(
        material.pbr_metallic_roughness.base_color_factor.0,
        linear_palette(color)
    );
    let accessor = &model.accessors[primitive.attributes[&Valid(Semantic::Colors(0))].value()];
    let view = &model.buffer_views[accessor.buffer_view.unwrap().value()];
    let buffer = data.to_buffer_bytes();
    let start = view.byte_offset.unwrap().0 as usize;
    for bytes in buffer[start..].as_chunks::<4>().0 {
        assert_eq!(f32::from_le_bytes(*bytes), 1.0);
    }
}

#[test]
fn module_toggles_preserve_original_faces_opacity_and_seams() {
    let source = bloq_graph::GalleryItem::ThreeBitAdder.build();
    let graph = source.flatten().unwrap();
    let modules = crate::ModuleView::from_graph(&source, &graph).unwrap();
    let (data, ranges) = module_html_geometry(&graph, 2.0, &[], Some(&modules));
    let ordinary = block_graph_as_gltf_data(&graph, 2.0);
    assert_eq!(data.triangles, ordinary.triangles);
    assert_eq!(data.lines, ordinary.lines);
    assert_eq!(data.to_buffer_bytes(), ordinary.to_buffer_bytes());

    let (model, toggles) = data.module_model(&ranges);
    assert_eq!(model.buffers[0].uri, ordinary.to_model().buffers[0].uri);
    let mut primitive_index = 0;
    let mut owners = BTreeSet::new();
    let mut seams = 0;
    let mut transparent = 0;
    for (color, triangles) in &data.triangles {
        let mut next_triangle = 0;
        for (owner, range) in &ranges[color] {
            assert_eq!(range.start, next_triangle);
            next_triangle = range.end;
            transparent += usize::from(color.a < 255);
            let primitive = &model.meshes[0].primitives[primitive_index];
            primitive_index += 1;
            let positions =
                &model.accessors[primitive.attributes[&Valid(Semantic::Positions)].value()];
            let colors =
                &model.accessors[primitive.attributes[&Valid(Semantic::Colors(0))].value()];
            assert_eq!(positions.byte_offset.unwrap().0 as usize, range.start * 36);
            assert_eq!(colors.byte_offset.unwrap().0 as usize, range.start * 48);
            assert_eq!(positions.count.0 as usize, range.len() * 3);
            assert_eq!(positions.count, colors.count);
            let index = primitive.material.unwrap().value();
            let material = &model.materials[index];
            if let Some(owner) = owner {
                owners.insert(*owner);
                let (_, _, original, highlight, alpha) = toggles
                    .iter()
                    .find(|(group, material, ..)| group == owner && *material == index)
                    .unwrap();
                assert_eq!(*original, linear_palette(*color));
                assert_eq!(*highlight, linear_palette(crate::module_color(*owner)));
                assert_eq!(
                    material.pbr_metallic_roughness.base_color_factor.0,
                    *highlight
                );
                assert_eq!(*alpha, if color.a < 255 { "BLEND" } else { "OPAQUE" });
            } else {
                seams += 1;
                assert_eq!(
                    material.alpha_mode,
                    Valid(if color.a < 255 {
                        AlphaMode::Blend
                    } else {
                        AlphaMode::Opaque
                    })
                );
                assert_eq!(
                    material.pbr_metallic_roughness.base_color_factor.0,
                    linear_palette(*color)
                );
            }
        }
        assert_eq!(next_triangle, triangles.len());
    }
    assert_eq!(owners.len(), modules.modules().len());
    assert!(seams > 0);
    assert!(transparent > 0);
    assert_eq!(
        model.meshes[0].primitives.len() - primitive_index,
        data.lines.len()
    );
}

#[test]
fn html_viewer_uses_editor_projection_and_no_tone_mapping() {
    let html = GltfData::default().to_html_str().unwrap();
    assert!(html.contains("model-viewer/4.2.0/"));
    assert!(html.contains("background-color: #D8E0E6"));
    assert!(html.contains("camera-orbit=\"45deg 54.7356deg auto\""));
    assert!(html.contains("field-of-view=\"45deg\""));
    assert!(html.contains("max-field-of-view=\"45deg\""));
    assert!(html.contains("tone-mapping=\"none\""));
    assert!(html.contains("aria-label=\"Reset graph view\""));
    assert!(html.contains("Graph axes: X and Y are spatial, Z is time"));
    for axis in ["X", "Y", "Z"] {
        assert!(html.contains(&format!("data-axis=\"{axis}\"")));
    }
    assert!(html.contains("viewer.addEventListener('camera-change', updateAxes)"));
}
