import subprocess, sys, shutil, os
from pathlib import Path
root = Path(__file__).resolve().parents[4]
S = Path(sys.argv[1])
files = {
 "onnx": root/"src/mlops_factory/backends/onnx_backend.py",
 "torch": root/"src/mlops_factory/backends/torch_backend.py",
 "vision": root/"src/mlops_factory/cases/vision/predictor.py",
 "nlp": root/"src/mlops_factory/cases/nlp/predictor.py",
}
MUT = [
 ("custom-op domain check off", "onnx", 'outside = sorted({d for d in facts.opset_domains if d not in STANDARD_DOMAINS})\n    custom = sorted({f"{d}:{op}" for d, op in facts.ops if d not in STANDARD_DOMAINS})', 'outside = []\n    custom = []'),
 ("no subgraph recursion", "onnx", 'elif an in (6, 11) and isinstance(av, memoryview):\n                    _scan_graph(av, acc, depth + 1)', 'elif an in (6, 11) and isinstance(av, memoryview):\n                    pass'),
 ("ignore data_location flag", "onnx", 'if number == 13 or (number == 14 and value == 1):', 'if number == 13:'),
 ("ignore external_data entries", "onnx", 'if number == 13 or (number == 14 and value == 1):', 'if number == 14 and value == 1:'),
 ("pickle check off", "onnx", 'return (len(data) >= 2 and data[0] == 0x80 and 2 <= data[1] <= 5) or data[:2] == b"PK"', 'return False'),
 ("provider fallback allowed", "onnx", 'if used != self._providers:', 'if False:'),
 ("onnx thread check off", "onnx", '    def load_bytes(self, data: bytes, *, threads: int) -> None:\n        """Check the structure of `data` and create the session from those bytes."""\n        check_threads(threads)', '    def load_bytes(self, data: bytes, *, threads: int) -> None:\n        """Check the structure of `data` and create the session from those bytes."""'),
 ("non-cpu provider allowed by default", "onnx", 'if self._providers != (CPU_PROVIDER,) and not allow_non_cpu:', 'if False:'),
 ("onnx imports torch", "onnx", 'import numpy as np\n\nfrom mlops_factory.backends.matrix_backend', 'import numpy as np\nimport torch  # noqa\n\nfrom mlops_factory.backends.matrix_backend'),
 ("mps failure continued on cpu", "torch", 'self._failure = DeviceFailure(f"a run on {self._device!r} failed ({type(exc).__name__})")\n                raise self._failure from None', 'self._device = "cpu"\n                return self._images(net, batch, torch) if self._layout == ob.IMAGES else self._tokens(net, batch, torch)'),
 ("failed backend still serves", "torch", '        if self._failure is not None:\n            raise DeviceFailure(', '        if False:\n            raise DeviceFailure('),
 ("mps fallback env ignored", "torch", 'if env.get("PYTORCH_ENABLE_MPS_FALLBACK", "") not in ("", "0"):', 'if False:'),
 ("torch threads not set", "torch", 'with self._lock, torch_threads(self._threads), torch.inference_mode():', 'with self._lock, torch.inference_mode():'),
 ("torch chunk padding off", "torch", 'out = np.empty((x.shape[0], N_CLASSES), dtype=np.float64)\n        for start in range(0, x.shape[0], CHUNK):\n            part = x[start : start + CHUNK]\n            k = part.shape[0]\n            if k < CHUNK:\n                part = np.concatenate([part, np.zeros((CHUNK - k, *x.shape[1:]), dtype=np.float32)])', 'out = np.empty((x.shape[0], N_CLASSES), dtype=np.float64)\n        for start in range(0, x.shape[0], CHUNK):\n            part = x[start : start + CHUNK]\n            k = part.shape[0]'),
 ("parity atol ignored", "torch", 'diff = assert_parity(reference, backend, p, atol=bound)', 'diff = assert_parity(reference, backend, p, atol=1e9)'),
 ("label agreement unchecked", "torch", 'if agreement != 1.0:', 'if False:'),
 ("vision onnx source binding off", "vision", 'if manifest.inference_config.get(ONNX_SOURCE_KEY) != entry.digest:', 'if False:'),
 ("vision mobilenet onnx allowed", "vision", 'if recorded.kind == "onnxruntime" and model_id != "small-cnn":', 'if False:'),
 ("vision legacy always", "vision", 'legacy = check_legacy_record(recorded)', 'legacy = True'),
 ("vision pixels_input rounding", "vision", 'x = np.asarray(images, dtype=np.uint8).astype(np.float32) / np.float32(255.0)', 'x = np.asarray(images, dtype=np.uint8).astype(np.float32) * np.float32(1 / 255.0)'),
 ("nlp tfidf backend allowed", "nlp", 'resolve_kind("tfidf_linear", recorded)  # raises: only `legacy` is allowed for TF-IDF\n                raise PredictorLoadError("tfidf-logreg is served by the legacy path only")', 'pass\n                scorer = load_scorer(model_id, model_file, trusted=trusted)'),
 ("nlp onnx source binding off", "nlp", 'if manifest.inference_config.get(ONNX_SOURCE_KEY) != enc_doc.get("weights_digest"):', 'if False:'),
 ("nlp truncation off", "nlp", 'self._tok.enable_truncation(max_length=self.max_seq_length)', 'pass'),
 ("onnx token trim off", "onnx", 'self._run(np.ascontiguousarray(x[i : i + 1, :, :n])).reshape(-1) for i, n in enumerate(lengths)', 'self._run(np.ascontiguousarray(x[i : i + 1])).reshape(-1) for i, n in enumerate(lengths)'),
]
sel = [int(a) for a in sys.argv[2:]] if len(sys.argv) > 2 else range(len(MUT))
for i in sel:
    name, f, a, b = MUT[i]
    p = files[f]
    orig = p.read_text()
    if a not in orig:
        print(f"[{i}] {name}: PATTERN NOT FOUND"); continue
    bak = S / "mut" / f"{f}.bak"
    shutil.copy(p, bak)
    try:
        p.write_text(orig.replace(a, b, 1))
        r = subprocess.run(["uv","run","--frozen","pytest","-q","-x","-n","4","tests/unit/test_v03_dl_backends.py","tests/integration/test_v03_dl_backends.py","-p","no:cacheprovider"], cwd=root, capture_output=True, text=True, env={**os.environ, "FACTORY_NO_NETWORK":"1"})
        tail = [l for l in r.stdout.splitlines() if l.startswith("FAILED") or " passed" in l or " failed" in l][-2:]
        print(f"[{i}] {name}: {'KILLED' if r.returncode != 0 else 'SURVIVED'} | {tail}")
    finally:
        shutil.copy(bak, p)
