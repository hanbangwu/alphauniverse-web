Reference
=========

How it fits together
--------------------

The website is built on the ``alphauniverse`` library, installed from its repository, which builds the library's artifacts (its documentation describes them). The server reads them over HTTP from the Hugging Face dataset repository ``ALPHAUNIVERSE_DATA`` at ``ALPHAUNIVERSE_DATA_REVISION``, through ``alphauniverse.data.data()`` and, for the jobs' ``encoded`` and ``joint_embedding``, ``server.projection.build.library_products``. It reads images, spectra and the catalog from the dataset they were built from, ``ALPHAUNIVERSE_SOURCE_REPO`` at its latest revision, downloaded into ``HF_HOME``. ``modal_app.py`` sets these to ``hanbangwu/alphauniverse`` at ``DATA_REVISION``, ``hanbangwu/alphauniverse-cosmos`` and ``/cache``. The server writes and reads its own artifacts in ``server.config.SERVER_DIR``, ``/cache`` on the Modal volume, each holding the products of every galaxy; after changing ``DATA_REVISION``, rerun its jobs. As in the library, code reads and writes each artifact only through its store, a ``Protocol`` beside the module that reads it with a file implementation: ``server.projection.store`` for the points and ``properties``, and ``UMAP_WEIGHTS_STORE``, ``TOKEN_SEARCH_STORE``, ``PAIRS_STORE`` and ``AION_PREDICTION_EMBEDDINGS_STORE`` beside their readers. The FastAPI app in ``server/main.py`` reads them in one Modal container; the SvelteKit web app, deployed on Vercel, calls it through a rewrite of ``/api``. ``main`` deploys to Modal through ``.github/workflows/ci-cd.yml``; the server's jobs run on Modal, started by hand.

=================================== =========================================== =========================================
Job                                 Reads                                       Writes
=================================== =========================================== =========================================
generate_properties                 the dataset, probabilities,                 properties
                                    joint_embedding
generate_maps                       the dataset, joint_embedding,               any_position_points
                                    token_search_<mode>_anywhere
generate_projections                the dataset, encoded                        mean_points, full_points,
                                                                                parametric_umap
=================================== =========================================== =========================================

Benchmarks write the files only they read beside these, and each benchmark builds the ones it reads that the volume lacks (:ref:`benchmark-files`):

=================================== =========================================== =========================================
Job                                 Reads                                       Writes
=================================== =========================================== =========================================
generate_pairs                      the dataset, encoded                        pairs_<modality>
=================================== =========================================== =========================================

Every artifact with one row per galaxy holds them in dataset row order, and the app relies on it without checking, so a build directory must come from one complete run. Each job commits the volume before it returns. The serving app reads what ``lifespan`` loads, including the search indexes' master menus, once, at start, and the rest of the library's products, such as the probed clusters of each search, on every request.

Features in code
----------------

``server/`` is the website's backend: ``login``, ``dataset``, ``encoding``, ``predictions``, ``search``, ``text_search`` and ``projection``, each serving its routes from its ``routes.py``, which ``server/main.py`` includes; ``login`` also holds the password check every route depends on, and ``projection/build`` holds the map jobs that ``modal_app.py`` runs. It searches and predicts through the ``alphauniverse`` library's public API and reads display data through its internals. An import-linter contract in ``pyproject.toml`` fails CI if ``server.main`` reaches a ``build`` package or a library of the ``build`` dependency group, which the serving image lacks.

=========================== ========================================
Feature                     Code
=========================== ========================================
Slot-level search           ``alphauniverse.search_by_slot``
Whole-mode search           ``alphauniverse.search_by_mode``
Query map                   ``alphauniverse.saliency``
Text search                 ``alphauniverse.search_by_text``
The map                     ``server.projection.build.maps``, run by ``generate_maps``
=========================== ========================================

``/galaxy/{galaxy}/image/{survey}/false_color`` maps each observed image code to its point on the image codec's lattice, the :math:`7 \times 5^4` points of ``server.encoding.false_color.IMAGE_CODE_LEVELS`` in :math:`[-1, 1]^5`; ``/galaxy/{galaxy}/image/{survey}/aion_prediction/false_color`` averages the lattice under each cell's stored distribution, read as search reads the query galaxy, which is the latent the image :term:`AION prediction` decodes. ``/galaxy/{galaxy}/spectrum/{survey}/false_color`` and ``/galaxy/{galaxy}/spectrum/{survey}/aion_prediction/false_color`` do the same with the spectrum codec's lookup-free quantizer, whose 1,024 codes are the corners of :math:`\{-1, 1\}^{10}` (``SPECTRUM_CODE_DIM``), over the 272 windows after the normalization token; the prediction's distribution is ``mean + coefficients @ directions`` on ``probability_basis``. Each projects its slots onto their first three principal components and scales each from its minimum to its maximum to a byte.

``generate_maps`` scores every galaxy against every other with ``server.projection.build.whole_mode.whole_mode_totals``, a copy of the library's former whole-mode scoring at any position that reads ``token_search_<mode>_anywhere`` (``token_search_<mode>`` for catalog values and the redshift) from the volume, which the library no longer builds, and writes ``any_position_points``. The joint embeddings only give UMAP one row per galaxy; the layout comes from the neighbor graph (:doc:`/methods/map`).

Artifacts
---------

The server sends each text query to ``QueryEmbedder.embed``, a method on whichever of an L4, A10G or L40S GPU is free first that stops after five idle minutes: on CPUs without AVX-512, a 9B query took about 6 s in bfloat16. It starts from a GPU memory snapshot taken after it loads the model from the volume, fetches the flash-attention kernel from the kernels hub and embeds one query, which compiles flash-linear-attention's Triton kernels. The starts that take Modal's snapshots, the first few on each GPU type after a deploy, do all of this in full.

``properties`` is a Parquet file of every galaxy's redshift, :term:`half-light radius` (``radius``, arcseconds), r magnitude (``r_magnitude``), :term:`axis ratio` (``axis_ratio``), Hα :term:`equivalent width` (``halpha_ew``, Å) and :term:`Dn4000` (``dn4000``), each measured where it has a value and predicted for every galaxy, with the prediction's width. The measured values are:

- the spectroscopic redshift where usable, DESI's before SDSS's;
- from the Legacy Survey's model of the galaxy: ``SHAPE_R``; :math:`22.5 - 2.5 \log_{10}` of the r flux in nanomaggies, null where the flux is not positive; and the axis ratio, null where both ellipticity components are 0, as in models round by construction;
- from the spectrum of the survey whose redshift is used, moved to the rest frame: Hα's equivalent width over 6,554.6 to 6,574.6 Å, against the mean of the median fluxes over 6,490 to 6,530 Å and 6,600 to 6,640 Å, positive for emission; and the Dn4000, the mean of :math:`f_\lambda \lambda^2` over 4,000 to 4,100 Å divided by its mean over 3,850 to 3,950 Å. Each band must lie inside the spectrum's unmasked pixels with at least 5 of them, and the continuum and both of the Dn4000's means must exceed three times their errors. So Hα is measured up to redshift 9,824 / 6,640 − 1 = 0.48 in DESI and 9,221.5 / 6,640 − 1 = 0.39 in SDSS.

The redshift's prediction is the median of AION's predicted distribution, and its width half the range from the distribution's 16th to its 84th percentile. Both spread each bin's probability evenly over the redshifts its token covers, from the bin below up to its own value: a distribution in one bin, 0.0059 wide, predicts the bin's center with a width of 0.0020, where the redshift :term:`AION prediction` takes the bin's top. A galaxy with a measured redshift read it, so its prediction is close to it; ``redshift_quality`` measures predictions without it. Likewise the joint embedding reads the Legacy Survey catalog values, so the radius, r magnitude and axis ratio predictions are close to the measured ones. The others come from ridge regression on the joint embedding, its penalty chosen by leave-one-out, fitted to the galaxies with a measured value. Those galaxies' own predictions come from 5-fold cross-validation, so none is fitted to its own value, and the RMS error of those predictions is the width, the same for every galaxy. The spectral ones' widths are measured only on galaxies with a spectrum. ``g_r`` is the observed Legacy Survey color, :math:`-2.5 \log_{10}` of the g to r flux ratio, null where either flux is not positive. ``/galaxies/property`` serves it.

.. autodata:: server.config.PROPERTIES
   :no-index:
   :no-value:

``mean_points`` (one row per galaxy) and ``full_points`` (one row per embedding, written survey by survey) are Parquet, and so is ``any_position_points``, one row per galaxy placed by :term:`whole-mode search` over every mode (:doc:`/methods/map`):

.. autodata:: server.config.POINTS
   :no-index:
   :no-value:

``parametric_umap`` is a ``torch.save`` file of the projector's weights.

.. _benchmark-files:

Benchmark files
~~~~~~~~~~~~~~~

``neighbor_quality`` reads the library's ``aion_prediction_embedding_<mode>_anywhere`` (``aion_prediction_embedding_<mode>`` for catalog values and the redshift), from ``/cache/artifacts`` on the volume, where the library's ``aion_prediction_embedding_quality`` wrote them. ``generate_pairs`` writes the pairs there too.

``pairs_image`` and ``pairs_spectrum`` are Parquet, in galaxy order. ``pairs_image`` holds, for every galaxy, the mean of AION's Legacy Survey image embeddings and WeMM-Embedding's embedding of the color image; ``pairs_spectrum`` holds, for every galaxy with a DESI spectrum, the mean of AION's DESI spectrum embeddings and WeMM-Embedding's embedding of the spectrum plot:

.. autodata:: benchmarks.text_search.build.pairs.PAIRS
   :no-index:
   :no-value:

HTTP API
--------

Every endpoint needs the password in the ``access-password`` Modal secret's ``ACCESS_PASSWORD``, sent as ``Authorization: Bearer <password>`` or in the ``password`` cookie, and otherwise answers ``401``. ``POST /login`` takes the bearer header and sets that cookie for 30 days, ``HttpOnly``, ``Secure`` and ``SameSite=Lax``. ``GET /login`` answers ``204`` with a valid password; the web app calls it first and loads nothing else until it succeeds, and any ``401`` sends the visitor to the login page. ``/docs``, ``/redoc`` and ``/openapi.json`` are public.

Every other endpoint is ``GET``; ``/projections/{projection}`` and ``/galaxies/property`` also answer ``HEAD``. A request whose ``If-None-Match`` matches the response's ETag gets ``304 Not Modified``. Artifact files carry Starlette's ETag, from size and modification time; every other response's ETag is an MD5 of its body. Every response carries ``Cache-Control: no-cache``.

``/saliency`` compares the selected images and spectra at any position, as search does: it computes the rows of its sample of galaxies (:doc:`/methods/query-maps`), and the server keeps them for the 8 most recently used pairs of galaxy and selected modes. A selection of catalog values alone builds the galaxy's agreement matrix, the log overlap of every galaxy at every slot, and the server keeps the 8 most recently used. These computations run one at a time.

.. openapi:: ../../web/openapi.json

Tests and CI
------------

``tests/`` repeats the folders of the code each file tests, so ``tests/server/search/test_export.py`` tests ``server/search/export.py``. Tests swap the library's and the server's stores and the dataset for in-memory fakes, as the library's tests do, and ``tests/products.py`` writes random galaxies into them through the stores' own writers. A fake points or properties store writes its table to a temporary file only when a route serves it. Search's inverted file indexes are written as one cluster per AION modality. The codecs run at random weights; no test downloads weights. ``/galaxy/{galaxy}/image/{survey}`` and ``/galaxy/{galaxy}/spectrum/{survey}`` are untested, ``generate_maps`` is tested for its neighbors but not its UMAP layout, which needs more galaxies than UMAP's 15 neighbors, and the web app has no tests.

Continuous integration lints and tests every pull request, checks that ``web/openapi.json`` is current and builds these docs with warnings as errors. On ``main``, once lint, tests and the ``openapi.json`` check pass, it deploys to Modal's ``main`` environment. Running the workflow by hand on any branch deploys that branch to the ``dev`` environment, which has its own app, volume and secrets. Vercel builds every branch: production builds from ``main`` and calls the ``main`` app, and preview builds from every other branch call the ``dev`` app, whose URL ``PUBLIC_API_URL`` holds in each Vercel environment. ``web/vercel.ts`` reads it at build time to rewrite ``/api`` to that app, so the browser keeps one origin and sends the cookie with every request, including DuckDB's. Each Modal environment needs its own ``access-password`` secret. The ``dev`` app runs whichever branch last ran the workflow, so previews share it.
