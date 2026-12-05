How-to guides
=============

Every command runs from the repository root and needs `uv <https://docs.astral.sh/uv/>`_; the web app also needs `bun <https://bun.sh>`_.

Run the site locally
--------------------

Download the library's products into ``artifacts`` (the library's documentation describes how they are built), add the server's, then serve the API from them and the web app, which reaches ``http://127.0.0.1:8000`` through Vite's ``/api`` proxy:

.. code-block:: sh

   uv run hf download hanbangwu/alphauniverse --repo-type dataset --local-dir artifacts
   ACCESS_PASSWORD=local uv run fastapi dev server/main.py
   cd web && bun install && bun run dev

Enter the same password at ``/login``. The server's products (``properties`` and the points) are not on Hugging Face; copy them from the volume into ``ALPHAUNIVERSE_SERVER_DIR``. The API reads the Hugging Face dataset (24.33 GB at the pinned revision). The first text search downloads WeMM-Embedding.

Build the server's artifacts
----------------------------

The server's artifacts are built on Modal, from the library's artifacts at ``/cache``, into ``ALPHAUNIVERSE_SERVER_DIR`` (``ALPHAUNIVERSE_DATA_DIR`` by default); see :doc:`reference` for what each writes:

.. code-block:: sh

   uv run modal run modal_app.py::generate_properties
   uv run modal run modal_app.py::generate_maps
   uv run modal run modal_app.py::generate_projections

A failed server job leaves its artifacts incomplete; rerun it. Delete ``pairs_image`` and ``pairs_spectrum`` after the library's text model changes: they hold its embeddings, which ``text_search_quality`` scores queries against and rebuilds.

These commands write to the volume production serves from. To build into the ``dev`` Modal environment instead, which has its own app, volume and secrets, add ``--env dev`` after ``modal run``.

Preview a branch
----------------

Run the CI/CD workflow by hand on the branch to deploy it to the ``dev`` app:

.. code-block:: sh

   gh workflow run ci-cd.yml --ref <branch>

The branch's Vercel preview then calls that app.

Update the API schema
---------------------

After changing a route or response model in ``server/main.py`` or a module's ``routes.py``:

.. code-block:: sh

   uv run python -m scripts.openapi
   cd web && bun run check

The first regenerates ``web/openapi.json``; the second regenerates the web app's client from it and typechecks.

Run the tests and linters
-------------------------

.. code-block:: sh

   uv run --group build pytest
   uv run ruff check server benchmarks scripts tests modal_app.py
   uv run ruff format server benchmarks scripts tests modal_app.py
   uv run lint-imports
   cd web && bun run lint && bun run check

Tests need no Modal, GPU or network. Each run replaces ``.fixtures`` with the fixture.

Run a benchmark
---------------

.. code-block:: sh

   uv run modal run -m benchmarks.backend_performance                                   # --runs, default 30
   uv run modal run -m benchmarks.projection.build.projection_quality
   uv run modal run -m benchmarks.text_search.text_search_quality                       # --half, default development, or sealed
   uv run modal run -m benchmarks.text_search.text_search_sheet                         # --out, default text_search_sheet.html; --earlier, an earlier sheet's .json
   uv run --group build modal run -m benchmarks.predictions.build.redshift_quality
   uv run --group build modal run -m benchmarks.projection.build.neighbor_quality

Each first builds the files only benchmarks read that the volume lacks; delete them to rebuild. Each writes its report to ``docs/benchmarks/<script>.json``.

From GitHub, start the Benchmark workflow from the Actions tab, pick a branch, a script and optionally its flags. The report is the run's artifact; the workflow does not commit it. A job past six hours stops without a report.

Build this documentation
------------------------

.. code-block:: sh

   uv run --group docs make -C docs html

The site is written to ``docs/_build/html``. Any warning fails the build, as it does in CI. The benchmark pages read the reports relative to ``docs/``, so build from the Makefile.
