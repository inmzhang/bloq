// A first save must work even when the recovery WASM cannot be downloaded.
self.fetch = async () => { throw new Error("Unexpected fetch during empty recovery"); };
await import("../recovery_worker.js");
