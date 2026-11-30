# Bundled tokenizer file

`9b5ad71b2ce5302211f9c61530b329a4922fc6a4` is tiktoken's `cl100k_base.tiktoken` encoding file, unchanged. It's stored under the name tiktoken gives it in its cache: the SHA-1 of its download URL.

`ingest.py` points `TIKTOKEN_CACHE_DIR` here, so chunking works offline and nothing is downloaded on first run. tiktoken checks the file's SHA-256 (`223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7`) before using it. Set `TIKTOKEN_CACHE_DIR` yourself to use a different cache.
