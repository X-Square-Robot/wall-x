# Third-party sources and release scope

The repository's LICENSE governs Wall-X code. Preserve upstream copyright and
license headers when redistributing modified sources.

Qwen3.5 model, configuration, and processor-adjacent files retain the
Qwen/Hugging Face Apache-2.0 notices. Their VLA adaptations are maintained in
this repository; this repository does not run the Transformers modular-code
generator.

Runtime dependencies include PyTorch, Hugging Face Transformers and LeRobot,
flash-linear-attention, causal-conv1d, NumPy, and SciPy. These are separately
installed projects, not relicensed by this repository. Consult each installed
distribution's license and notices when building a redistributable environment.
Existing vendored harrix and x2robot_utils code retains its source attribution.

No model weights or datasets are included in the code distribution. The code
license does not establish redistribution rights or a license for a particular
checkpoint or dataset. A model release must supply its own approved LICENSE,
model card, source attribution, and downloadable assets.

The public Qwen3.5 path uses PyTorch/SDPA, FLA, and causal-conv1d. Optional
private accelerator binaries, private datasets, credentials, and private
deployment services are not part of this distribution.
