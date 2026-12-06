---
paths:
  - "server/**"
  - "modal_app.py"
  - "benchmarks/**"
  - "scripts/**"
  - "tests/**"
  - ".github/workflows/**"
  - "web/src/**"
---

# Docs upkeep

- A change to a file below re-reads the pages in `docs/` it feeds and, in the same pull request, corrects any statement, formula, figure or caption it makes wrong:

  | Code                                                                                      | Pages                                                         |
  | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
  | `server/projection/build/properties.py`                                                   | `dev/reference.rst`, `glossary.rst`                           |
  | `server/projection/build/{parametric_umap,maps}.py`                                       | `methods/map.rst`, `dev/reference.rst`                        |
  | `server/config.py`, `server/projection/store.py`                                          | `dev/reference.rst`                                           |
  | `server/main.py`, `server/responses.py`, `server/*/routes.py`, `server/login/password.py` | `dev/reference.rst`, `dev/behavior.rst`                       |
  | `modal_app.py`                                                                            | `dev/reference.rst`, `dev/how-to.rst`                         |
  | `benchmarks/**`                                                                           | `dev/benchmarks.rst`, `benchmark_plots.py`, `dev/how-to.rst`  |
  | `tests/**`, `.github/workflows/**`                                                        | `dev/reference.rst`, `dev/how-to.rst`                         |
  | `web/src/**`                                                                              | `using.rst`, `dev/behavior.rst`, the matching `methods/` page |

- A term a page introduces gets a `glossary.rst` entry, and the page links it with `:term:`.
- A schematic whose subject changes is redrawn in the same pull request.
