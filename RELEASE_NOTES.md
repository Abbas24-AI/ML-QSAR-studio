# ML-QSAR Studio 2.1.0

This source release packages the application snapshot used in the six-target IC50 manuscript benchmark. Application Python files are byte-identical to the inspected local snapshot. Release additions are licensing, provenance and distribution documentation; no modeling behavior was changed.

Run: python -m qsar_gui. CLI: python -m qsar_gui.cli --help. Install dependencies from requirements.txt in an isolated Python environment; the benchmark used Python 3.11.18 on macOS ARM64. Cross-platform installation and complete interactive GUI equivalence have not been established.

The public repository previously stored modules at its root. This release uses the canonical qsar_gui package in a dedicated release branch, leaving historical main untouched. Prefer the curated release ZIP over older uploaded ZIPs or legacy root modules.

Validation results are recorded in the manuscript revision archive. No benchmark datasets or model pickle files are included in this software distribution.
