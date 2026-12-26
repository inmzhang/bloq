"""Focused checks for snapshot retention, aliases, and editor subpaths."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import importlib.util

# Do not shadow Python's standard startup module named `site`.
spec = importlib.util.spec_from_file_location("bloq_site", Path(__file__).with_name("site.py"))
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)


class SiteAssemblyTest(unittest.TestCase):
    def test_vm_reexport_links_to_local_simulator_docs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "Cargo.lock").write_text("package = []\n")
            rustdoc = root / "rustdoc"
            alias = rustdoc / "bloq_vm" / "struct.Simulator.html"
            target = rustdoc / "bloq_sim" / "struct.TableauSimulator.html"
            alias.parent.mkdir(parents=True)
            target.parent.mkdir()
            alias.write_text('<a href="bloq_sim::TableauSimulator::measure">Measure</a>')
            target.write_text('<h1 id="method.measure">Measure</h1>')
            site.fix_rustdoc_links(root, rustdoc)
            self.assertEqual(site.HtmlReferences(alias.read_text()).links, [
                "../bloq_sim/struct.TableauSimulator.html#method.measure",
            ])
            site.check_links_and_privacy(rustdoc)

    def test_rustdoc_repairs_yansi_link_without_rust_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "Cargo.lock").write_text('[[package]]\nname = "yansi"\nversion = "1.0.1"\n')
            rustdoc = root / "rustdoc"
            rustdoc.mkdir()
            caller = rustdoc / "index.html"
            caller.write_text('<a href="crate#per-style">Style</a>')
            site.fix_rustdoc_links(root, rustdoc)
            self.assertEqual(site.HtmlReferences(caller.read_text()).links, [
                "https://docs.rs/yansi/1.0.1/yansi/#per-style",
            ])

    def test_rustdoc_resolves_only_unambiguous_members(self):
        with tempfile.TemporaryDirectory() as temporary:
            rustdoc = Path(temporary)
            owner = rustdoc / "provider"
            owner.mkdir()
            (owner / "struct.Item.html").write_text('<h1 id="method.new"></h1><h2 id="method.get"></h2>')
            (owner / "trait.Item.html").write_text('<h1 id="tymethod.get"></h1>')
            caller = rustdoc / "index.html"
            caller.write_text(
                '<a href="provider::Item">Item</a>'
                '<a href="provider::Item::get">Get</a>'
                '<a href="provider::Item::new">New</a>'
            )
            site.fix_rustdoc_links(site.ROOT, rustdoc)
            self.assertEqual(site.HtmlReferences(caller.read_text()).links, [
                "provider::Item", "provider::Item::get", "provider/struct.Item.html#method.new",
            ])

    def test_retention_immutable_sources_aliases_and_relative_editor_assets(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output"
            for name, source in (("dev", "development"), ("v0.1.0", "release-commit")):
                root = output / "docs" / name
                pages = ["index.html", "api/python.html", "api/rust/bloq/index.html", "guide.html"]
                for page in pages:
                    path = root / page
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("retained content")
                (root / "searchindex.js").write_text("search index")
                site.write_json(root / "build.json", {"name": name, "source": source, "label": name, "path": f"docs/{name}/", "package_version": "0.1.0", "pages": pages})
            release = output / "docs" / "v0.1.0" / "guide.html"
            before = release.read_bytes()
            self.assertTrue(site.release_exists(output, "v0.1.0", "release-commit"))
            with self.assertRaisesRegex(ValueError, "different source"):
                site.release_exists(output, "v0.1.0", "moved-tag")
            with self.assertRaises(ValueError):
                site.tag_commit("../outside")
            manifest = site.version_manifest(output)
            self.assertIsNone(manifest["stable"])
            self.assertEqual(manifest["default"], "dev")
            with self.assertRaisesRegex(ValueError, "release-tag"):
                site.stable_alias(output, "dev")
            site.stable_alias(output, "v0.1.0")
            manifest = site.version_manifest(output)
            self.assertEqual(manifest["stable"], "v0.1.0")
            self.assertEqual(manifest["default"], "dev")
            self.assertEqual(release.read_bytes(), before)
            self.assertEqual((output / "docs" / "stable" / "guide.html").read_bytes(), before)
            site.site_entrypoints(output, manifest)
            self.assertEqual(site.HtmlReferences((output / "index.html").read_text()).redirect, "docs/dev/")
            self.assertEqual(site.HtmlReferences((output / "docs" / "index.html").read_text()).redirect, "dev/")
            for page in ("index.html", "api.html"):
                self.assertEqual(site.HtmlReferences((output / "pydoc" / page).read_text()).redirect, "../docs/dev/api/python.html")
            self.assertIn("<title>bloq</title>", (output / "index.html").read_text())
            rustdoc = Path(temporary) / "rustdoc"
            caller = rustdoc / "consumer" / "nested" / "index.html"
            caller.parent.mkdir(parents=True)
            caller.write_text(
                '<a href="provider_lib::config::Limits">Limits</a>'
                '<a href="provider_lib::config::Limits::bounded">Constructor</a>'
                '<a href="provider_lib::config::Action::Decode">Variant</a>'
                '<a href="bloq_viz::svg::ActionDagVizExt::to_svg">Render</a>'
            )
            for filename, anchor in (
                ("struct.Limits.html", "method.bounded"),
                ("enum.Action.html", "variant.Decode"),
            ):
                target = rustdoc / "provider_lib" / "config" / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f'<h1 id="{anchor}">API</h1>')
            trait = rustdoc / "bloq_viz" / "svg" / "trait.ActionDagVizExt.html"
            trait.parent.mkdir(parents=True)
            trait.write_text('<h1 id="tymethod.to_svg">to_svg</h1>')
            site.fix_rustdoc_links(site.ROOT, rustdoc)
            self.assertIn("trait.ActionDagVizExt.html#tymethod.to_svg", caller.read_text())
            site.check_links_and_privacy(rustdoc)
            caller.write_text('<a href="provider_lib::config::Missing">Missing</a>')
            site.fix_rustdoc_links(site.ROOT, rustdoc)
            with self.assertRaisesRegex(ValueError, "missing local target"):
                site.check_links_and_privacy(rustdoc)
            (output / "index.html").write_text('<a href="target.html#example">Example</a>')
            (output / "target.html").write_text('<h1 id="example">Example</h1>')
            site.check_links_and_privacy(output)
            (output / "index.html").write_text('<a href="target.html#impl-%3CT%3E">Type</a>')
            (output / "target.html").write_text('<h1 id="impl-%3CT%3E">Type</h1>')
            site.check_links_and_privacy(output)
            (output / "index.html").write_text('<a href="target.html#example">Example</a>')
            (output / "target.html").write_text('<h1 id="other">Example</h1>')
            with self.assertRaisesRegex(ValueError, "missing anchor"):
                site.check_links_and_privacy(output)
            for project in ("bloq-paper", "bloq-experiments"):
                (output / "index.html").write_text(
                    f'<a href="https://github.com/inmzhang/{project}">Source</a>'
                )
                with self.assertRaisesRegex(ValueError, "private source"):
                    site.check_links_and_privacy(output)
            (output / "index.html").write_text('<p>../bloq-paper/src/main.tex</p>')
            with self.assertRaisesRegex(ValueError, "private source"):
                site.check_links_and_privacy(output)
            (output / "index.html").write_text('<a href="target.html#example">Example</a>')
            (output / "target.html").write_text('<h1 id="example">Example</h1><p>/Users/private/build</p>')
            with self.assertRaisesRegex(ValueError, "build-host"):
                site.check_links_and_privacy(output)
            (output / "target.html").write_text('<h1 id="example">Example</h1>')
            for filename, content in (
                ("metadata.json", '{"creator": "bloq-experiments"}'),
                ("figure.svg", '<svg><metadata>bloq-paper</metadata></svg>'),
                ("bundle.wasm", "/home/build-user/workspace/source.rs"),
            ):
                asset = output / filename
                asset.write_text(content)
                with self.assertRaisesRegex(ValueError, "private source or build-host"):
                    site.check_links_and_privacy(output)
                asset.unlink()
            cache = output / "docs" / "dev" / ".doctrees"
            cache.mkdir()
            (cache / "environment.pickle").write_bytes(b"build cache")
            with self.assertRaisesRegex(ValueError, "build cache must not be published"):
                site.check_links_and_privacy(output)
            (cache / "environment.pickle").unlink()
            cache.rmdir()
            bundle = Path(temporary) / "bundle"
            (bundle / "build").mkdir(parents=True)
            (bundle / "index.html").write_text("bundle wrapper")
            for filename in ("compile_worker.js", "recovery_worker.js", "recovery_storage.js"):
                (bundle / filename).write_bytes((site.ROOT / "bloq_editor" / "web" / filename).read_bytes())
            for loader in ("bloq_editor.js", "bloq_editor_worker.js"):
                (bundle / "build" / loader).write_text("export default function init() {}")
            module = b"\x00asm\x01\x00\x00\x00"
            (bundle / "build/bloq_editor_bg.wasm").write_bytes(module)
            worker = bundle / "build/bloq_editor_worker.wasm"
            with self.assertRaisesRegex(ValueError, "missing build/bloq_editor_worker.wasm"):
                site.copy_editor(bundle, output, "editor-commit", "0.1.0")
            worker.write_bytes(module + str(Path.home()).encode())
            with self.assertRaisesRegex(ValueError, "build host paths"):
                site.copy_editor(bundle, output, "editor-commit", "0.1.0")
            worker.write_bytes(module)
            editor = bundle / "build/bloq_editor.js"
            previous = editor.read_text()
            editor.write_text(previous + "\nexport function compile_in_worker() {}")
            with self.assertRaisesRegex(ValueError, "bloq_editor.js contains worker binding compile_in_worker"):
                site.check_editor_assets(bundle)
            editor.write_text(previous)
            site.copy_editor(bundle, output, "editor-commit", "0.1.0")
            site.check(output, links=False)
            for filename in ("compile_worker.js", "recovery_worker.js"):
                script = output / "editor" / filename
                previous = script.read_text()
                with self.subTest(script=filename), self.assertRaisesRegex(ValueError, filename):
                    script.write_text(previous.replace("./build/bloq_editor_worker.js", "./build/bloq_editor.js"))
                    site.check(output, links=False)
                script.write_text(previous)
            (output / "editor/build/bloq_editor_worker.js").unlink()
            with self.assertRaisesRegex(ValueError, "missing build/bloq_editor_worker.js"):
                site.check(output, links=False)
            entry = manifest["versions"][0]
            entry["pages"].append("../../versions.json")
            site.write_json(output / "versions.json", manifest)
            with self.assertRaisesRegex(ValueError, "invalid page"):
                site.check(output, links=False)

    def test_worker_build_stages_only_the_web_loader_and_module(self):
        for optimizer in (None, "/bin/wasm-opt"):
            with self.subTest(optimizer=optimizer), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                target = root / "custom-target"
                commands = []

                def run(args, **kwargs):
                    commands.append(args)
                    if args[:2] == ["cargo", "metadata"]:
                        return site.json.dumps({"target_directory": str(target)})
                    if args[0] == "wasm-bindgen":
                        stage = args[args.index("--out-dir") + 1]
                        (stage / "bloq_editor_worker.js").write_text("loader")
                        (stage / "bloq_editor_worker_bg.wasm").write_bytes(b"unoptimized")
                    if args[0] == optimizer:
                        args[args.index("-o") + 1].write_bytes(b"optimized")

                with patch.object(site, "ROOT", root), patch.object(site, "run", run), patch.object(site.shutil, "which", return_value=optimizer):
                    self.assertEqual(site.build_worker(site.web_environment()), target)
                self.assertIn("bloq_editor_worker", commands[0])
                self.assertIn("--locked", commands[0])
                bindgen = next(args for args in commands if args[0] == "wasm-bindgen")
                self.assertIn("--omit-default-module-path", bindgen)
                self.assertEqual(bindgen[-1], target / "wasm32-unknown-unknown/web-release/bloq_editor_worker.wasm")
                output = root / "bloq_editor/web/build"
                self.assertEqual(sorted(p.name for p in output.iterdir()), ["bloq_editor_worker.js", "bloq_editor_worker.wasm"])
                self.assertEqual((output / "bloq_editor_worker.wasm").read_bytes(), b"optimized" if optimizer else b"unoptimized")


if __name__ == "__main__":
    unittest.main()
