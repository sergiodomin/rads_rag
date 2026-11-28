"""Persistent Qdrant storage for the existing exact cosine ranking."""

from hashlib import sha256
from threading import Lock

import numpy as np

LOCAL_PATH = "output/qdrant-local"
SERVER_URL = "http://127.0.0.1:6333"


def collection_name(run_id, encoder, segmentation):
    digest = sha256(f"{run_id}:{encoder}:{segmentation}".encode()).hexdigest()[:24]
    return f"rads_v1_{digest}"


class QdrantStore:
    def __init__(self, path):
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as error:
            raise ValueError(
                "Instala el extra qdrant con uv sync --locked --extra qdrant.") from error
        self.models = models
        self._lock = Lock()
        self.mode = "embedded" if path is not None else "server"
        if path is not None:
            # HTTP handlers can run on different threads. Serialize access to SQLite.
            self.client = QdrantClient(path=str(path), force_disable_check_same_thread=True)
        else:
            self.client = QdrantClient(url=SERVER_URL, timeout=30, trust_env=False)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.client.close()

    def verify(self, name, dimension, count):
        with self._lock:
            if not self.client.collection_exists(name):
                raise ValueError(f"Falta {name} en Qdrant. Ejecuta qdrant-import.")
            vectors = self.client.get_collection(name).config.params.vectors
            actual = self.client.count(name, exact=True).count
        if (not isinstance(vectors, self.models.VectorParams) or vectors.size != dimension
                or vectors.distance != self.models.Distance.COSINE or actual != count):
            raise ValueError(f"Colección Qdrant incompatible o incompleta: {name}.")

    def upload(self, name, rows, matrix, documents):
        models = self.models
        with self._lock:
            if not self.client.collection_exists(name):
                self.client.create_collection(name, vectors_config=models.VectorParams(
                    size=matrix.shape[1], distance=models.Distance.COSINE))
            for start in range(0, len(rows), 128):
                points = []
                for position, row in enumerate(rows[start:start + 128], start=start):
                    doc = documents[row["document_id"]]
                    points.append(models.PointStruct(
                        id=position, vector=matrix[position].tolist(),
                        payload={**row, "document_version": doc.get("version"),
                                 "document_role": doc.get("role")},
                    ))
                self.client.upsert(name, points, wait=True)
        self.verify(name, matrix.shape[1], len(rows))

    def rank(self, name, vector, rows):
        positions = {row["_qdrant_id"]: position for position, row in enumerate(rows)}
        models = self.models
        with self._lock:
            hits = self.client.query_points(
                name, query=np.asarray(vector).reshape(-1).tolist(),
                limit=len(positions), with_payload=False,
                query_filter=models.Filter(must=[models.HasIdCondition(has_id=list(positions))]),
                search_params=models.SearchParams(exact=True) if self.mode == "server" else None,
            ).points
        scores = {hit.id: hit.score for hit in hits}
        if scores.keys() != positions.keys() or not np.isfinite(list(scores.values())).all():
            raise ValueError(f"Qdrant no devolvió todos los pasajes esperados de {name}.")
        ordered = sorted(scores, key=lambda key: (-scores[key], positions[key]))
        return [positions[key] for key in ordered], [scores[key] for key in ordered]
