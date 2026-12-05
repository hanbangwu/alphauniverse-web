Benchmarks
==========

Each benchmark runs on Modal against the production artifacts and writes ``docs/benchmarks/<script>.json``. Each section below is drawn from one committed report when the docs build, and names its commit and date; figures compare only within one run. :doc:`how-to` runs them.
Projection quality
------------------

How faithfully does the :term:`parametric UMAP` projection behind ``mean_points`` and ``full_points`` keep neighbors? ``projection_quality`` takes 10,000 embeddings at random, projects them, and compares each embedding's :math:`k` nearest neighbors by cosine distance in 768 dimensions, :math:`N_k(i)`, with its :math:`k` nearest on the map, :math:`\hat N_k(i)`, for :math:`k = 15` and :math:`100`:

.. math::

   \text{preservation} = \frac{1}{n} \sum_i \frac{|N_k(i) \cap \hat N_k(i)|}{k},
   \qquad
   \text{trustworthiness} = 1 - \frac{2}{n k (2n - 3k - 1)}
   \sum_i \sum_{j \in \hat N_k(i)} \max\bigl(0,\, r(i, j) - k\bigr),

where :math:`r(i, j)` is :math:`j`'s rank among :math:`i`'s neighbors in 768 dimensions. Preservation is 1 when the map keeps every neighbor; random positions would keep :math:`k / (n - 1)`. Trustworthiness penalizes points that look close on the map but are far apart in 768 dimensions; random positions score near 0.5.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import projection_quality

   show(projection_quality())

Text search quality
-------------------

Does a query find the galaxies it describes, rather than the galaxies any query ranks high? ``text_search_quality`` ranks every galaxy with nine pairs of opposite descriptions. Each side's answer is a third of a measured value in ``properties`` (:doc:`reference`): the top third for the first side, the bottom third for the second.

============== ================================ =======
Pair           Value                            Mode
============== ================================ =======
color          g − r                            images
size           :term:`half-light radius`        images
brightness     r magnitude                      images
shape          :term:`axis ratio`               images
emission       Hα :term:`equivalent width`      spectra
break          :term:`Dn4000`                   spectra
redshift       redshift
============== ================================ =======

Each side has six phrasings: the first, third and fifth form the *development* half, which chooses a method, and the others the *sealed* half, which judges it once. The first six pairs describe what a mode shows; the last is a physical property.

A method scores galaxy :math:`g` for the query direction :math:`\tilde t` of :doc:`/methods/text-search`, over a set of modes: *everything*, *images* (the Legacy Survey and HSC images), *spectra* (DESI and SDSS) or *catalogs* (the catalog values and redshift).

- *search*: :math:`\tilde t` against the sum of the stored vectors over the set's modes, the set's share of :math:`s(g \mid t)`, which includes its part of the combination views; over every mode, :math:`s(g \mid t)` as text search ranks.
- *search framed*: the same, with the query written after its mode set's framing, none for everything, "an image of", "the spectrum of" or "the photometry of", and less the mean of the generic queries with that framing.
- *views*: the mean of :math:`\cos(\tilde t, \tilde e)` over WeMM-Embedding's embeddings :math:`e` of the galaxy's observed image and DESI spectrum plot, each less its modality's mean, at unit length.

For each side, among the galaxies with the value:

- *average precision* (AP) ranks them by the phrasing's score: it averages, over every galaxy in the side's third, the fraction in that third among the galaxies ranked at or above it;
- *specificity* is that AP less the AP of the opposite side's phrasing on the same third;
- the *edit null* is the 95th percentile of the absolute change in AP over random edits of the pair's two directions, each the size of the edit from one to the other, about their midpoint;
- the *random null* is the 95th percentile of AP over random unit directions;
- a phrasing *passes* when its specificity exceeds the edit null and its AP exceeds its third's base rate, the AP of a random ranking.

The random null is reported, not required: random directions rank mostly along the few axes that dominate the galaxies' variance, which every property here follows to some degree, so it measures how strongly a property lies along them.

*Cross-pair separation* scores every pair's phrasings on every pair's thirds: the mean over both sides of the specificity a phrasing pair would have there. A pair's own phrasings should separate its thirds better than the other pairs' phrasings do.

Over all galaxies with the value, *precision@32* is the fraction of the phrasing's top 32 in its own third and in the opposite third. Over all galaxies, as text search shows them, *page precision@32* is the same fraction with AION's predicted value standing in for a missing measurement, placed in the measured thirds, and *page measured@32* is the fraction of those 32 that are measured. The predicted values come from the same embeddings the search reads, so the page figures describe what a reader sees rather than test it.

*Image percentile@32* needs no label: among the galaxies with a Legacy Survey image, it is the mean percentile, under *views* over the observed image alone, of the phrasing's top 32. The stored vectors predict views from AION embeddings, so it measures whether the prediction ranks a query as the galaxy's real image would. *Views* over images alone is the reference, so it scores near 1 by construction.

Five morphology classes have six phrasings each, split into halves as above: spiral, elliptical, edge-on, merger and irregular. They have no labels. For each method, *overlap@8* between two classes is the mean, over the half's three phrasing pairs, of the fraction of the 8 galaxies text search shows first that both phrasings share; a method that tells the classes apart keeps it near zero. For each phrasing the report also keeps the median r magnitude of that page and the image percentile@8 of its top 8 galaxies with a Legacy Survey image.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import text_search_quality

   show(text_search_quality())

Redshift without spectra
------------------------

How well does AION predict a redshift from images and catalog values alone? ``redshift_quality`` encodes every galaxy with a usable spectroscopic redshift again from its Legacy Survey and HSC data, with its spectra and redshift hidden, and predicts the redshift. It compares the median of the predicted distribution, with each bin's probability spread over the redshifts its token covers as ``properties`` takes it, with the measured value, DESI's where usable and otherwise SDSS's. For :math:`\Delta = (z_\text{AION} - z) / (1 + z)` it reports the bias, the median of :math:`\Delta`; the scatter, 1.4826 times its median absolute deviation; and the outlier rate, the share with :math:`|\Delta| > 0.15`. The redshifts ``properties`` predicts from the stored predictions, which read the spectra and redshift, are scored the same way as the reference, over all galaxies and by survey.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import redshift_quality

   show(redshift_quality())

Neighborhoods
--------------

Are a galaxy's nearest galaxies like it, and does one vector per galaxy show them? ``neighbor_quality`` asks two things of the stored :term:`token embeddings <token embedding>` and :term:`AION prediction embeddings <AION prediction embedding>`, cut to their first 256 components, of their :term:`joint embeddings <joint embedding>` over all modes, of the token one's first 1,408, 704 and 352 principal components, and of AION's :term:`mean embeddings <mean embedding>`:

* how much of each mode's search top 10 the Euclidean top 10 of its gallery vectors keeps, and of full-object search each joint embedding's and principal-component cut's, for 2,000 queries against every galaxy;
* how much of each galaxy's 15 and 100 nearest, by full-object search at the same place in either space or by the cosine of mean embeddings, a map keeps nearest: a UMAP map built from each galaxy's 14 nearest by the token search, UMAP maps of the joint embeddings and the principal-component cuts, and the site's :term:`parametric UMAP` map of mean embeddings.

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import neighbor_quality

   show(neighbor_quality())

Request speed
-------------

``backend_performance`` starts a temporary copy of the server and times requests to it from a separate container, including Modal's network but not the visitor's. For ``GET /login``, a similarity search, a whole-mode search over all seven modes, a text search, a galaxy's image, its spectrum and its catalog table, it times the first request of each kind to a freshly started server (cold, paying for what that request loads first) and then 30 more to the running server (warm).

.. bokeh-plot::
   :source-position: none

   from bokeh.plotting import show

   from benchmark_plots import backend_performance

   show(backend_performance())
