# alphaUniverse

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/hanbangwu/alphauniverse/main/docs/_static/alphauniverse-header-dark.svg" />
  <img src="https://raw.githubusercontent.com/hanbangwu/alphauniverse/main/docs/_static/alphauniverse-header-light.svg" alt="alphaUniverse: the embedding-based virtual astronomical observatory" />
</picture>

The [**alphaUniverse website**](https://alphauniverse.aiforscientists.org) is a GUI for searching galaxies of the [COSMOS](https://en.wikipedia.org/wiki/COSMOS_field) field through [AION](https://arxiv.org/abs/2510.17960), [Polymathic](https://polymathic-ai.org/)'s foundation model for astronomy, with a [Legacy Survey](https://www.legacysurvey.org/viewer)-style sky view, parametric UMAP of AION embeddings, and data exports. It is built on the [`alphauniverse`](https://github.com/hanbangwu/alphauniverse) library.

Run the website locally with [uv](https://docs.astral.sh/uv/) and [bun](https://bun.sh):

```sh
export ALPHAUNIVERSE_DATA=hanbangwu/alphauniverse ALPHAUNIVERSE_SOURCE_REPO=hanbangwu/alphauniverse-cosmos  # name the data products and their dataset
ACCESS_PASSWORD=local uv run fastapi dev server/main.py                                                     # start server
cd web && bun install && bun run dev                                                                        # start web app
```

The server's data products are built by the `generate_*` jobs in `modal_app.py`, run on Modal with `uv run modal run modal_app.py::<job>`.
