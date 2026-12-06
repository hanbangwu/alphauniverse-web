---
paths:
  - "server/projection/build/parametric_umap.py"
  - "server/projection/build/properties.py"
  - "server/projection/build/maps.py"
  - "server/config.py"
  - "benchmarks/text_search/build/pairs.py"
  - "server/projection/store.py"
  - "modal_app.py"
  - "pyproject.toml"
---

# Pipeline

- A pull request that changes what a `generate_*` job writes names the jobs that must be rerun, in order, before the change can deploy.
- A change to an artifact's schema updates `tests/products.py` and the artifact's prose in `docs/dev/reference.rst` together.
- The server reads the library's artifacts through the library's modules, never by path.
- Code that reads an artifact larger than one batch reads it in batches into preallocated arrays, and never holds a second copy of it.
