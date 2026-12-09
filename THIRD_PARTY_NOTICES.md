# Third-party sources and release scope

The repository's LICENSE governs Wall-X code. Preserve upstream copyright and
license headers when redistributing modified sources.

The Wall-OSS (Qwen3.5) port is based on Wall-X main revision
ce2a1ae31d9ee1028b97ca40e3f66034cf8c0e5f and the model implementation at
0d5d6da122b55b44a9dbca73de7da37308210001. Qwen model, configuration and tokenizer
files retain the Qwen/Hugging Face Apache-2.0 notices. Their local VLA changes are
maintained in this repository; this repository does not run the Transformers
modular-code generator.

Runtime dependencies include PyTorch, Hugging Face Transformers and LeRobot,
flash-linear-attention, causal-conv1d, NumPy and SciPy. These are separately
installed projects, not relicensed by this repository. Consult each installed
distribution's license and notices when building a redistributable environment.
Existing vendored harrix and x2robot_utils code retains its source attribution.

No model weights or datasets are included in the code distribution. The code
license does not establish redistribution rights or a license for a particular
checkpoint or dataset. A model release must supply its own approved LICENSE,
model card, source attribution and downloadable assets.

The public Qwen3.5 path uses PyTorch/SDPA and FLA. Internal external_accel binaries,
private data, credentials, internal experimental models and private deployment
services are not part of this distribution.
