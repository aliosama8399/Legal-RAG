"""Process-wide gate for blocking CPU model inference (embeddings, reranker).

Under load (e.g. 50 concurrent users) every request would otherwise start its
own torch forward pass in a worker thread; dozens of parallel passes thrash the
CPU so badly that *every* request slows down and upstream clients (Qdrant,
vLLM) time out. Bounding concurrent passes makes requests queue fairly instead.
"""

import os
import threading

INFERENCE_GATE = threading.BoundedSemaphore(
    max(1, int(os.getenv("LAW_API_CPU_INFERENCE_CONCURRENCY", "4")))
)
