"""
build_faiss.py
--------------
Builds a FAISS index (cosine similarity via inner product on L2-normalised
embeddings) from the pre-computed embeddings.npy file.

Usage:
    python src/build_faiss.py \
        --embeddings_path index/embeddings.npy \
        --index_path index/faiss.index \
        --use_gpu
"""

import os
import argparse
import numpy as np
import faiss


# ──────────────────────────────────────────────────────────────────────────────
# Index builder
# ──────────────────────────────────────────────────────────────────────────────

def build_faiss_index(
    embeddings_path: str,
    index_path: str,
    use_gpu: bool = False,
    nlist: int = 100,
    use_ivf: bool = False,
) -> faiss.Index:
    """
    Builds and saves a FAISS index for cosine similarity search.

    Strategy
    --------
    • Embeddings are assumed to be L2-normalised (output of embed_images.py).
    • Cosine similarity == inner product on unit vectors.
    • Index type:
        - Flat (exact): IndexFlatIP  — best accuracy, O(N) search
        - IVF  (approx): IndexIVFFlat — faster for N > 100k
    """
    print(f"[INFO] Loading embeddings from {embeddings_path} …")
    embeddings = np.load(embeddings_path).astype("float32")
    N, D = embeddings.shape
    print(f"[INFO] Embeddings shape: {embeddings.shape}")

    # Ensure L2 normalisation (idempotent if already normalised)
    faiss.normalize_L2(embeddings)

    if use_ivf and N >= nlist * 39:
        # IVF index — better throughput at scale
        quantiser = faiss.IndexFlatIP(D)
        index = faiss.IndexIVFFlat(quantiser, D, nlist, faiss.METRIC_INNER_PRODUCT)
        print(f"[INFO] Training IVF index (nlist={nlist}) …")
        index.train(embeddings)
        index.nprobe = min(nlist, 16)  # cells to visit at query time
        index_type = "IVFFlat"
    else:
        # Exact flat index
        index = faiss.IndexFlatIP(D)
        index_type = "FlatIP"

    print(f"[INFO] Using index type: {index_type}")

    if use_gpu:
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            print("[INFO] Moved index to GPU.")
        except Exception as e:
            print(f"[WARN] GPU not available, using CPU: {e}")

    index.add(embeddings)
    print(f"[INFO] Index contains {index.ntotal} vectors.")

    # Save (always to CPU)
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    if use_gpu:
        index = faiss.index_gpu_to_cpu(index)
    faiss.write_index(index, index_path)
    print(f"[INFO] FAISS index saved → {index_path}")

    return index


# ──────────────────────────────────────────────────────────────────────────────
# Verification helper
# ──────────────────────────────────────────────────────────────────────────────

def verify_index(index_path: str, embeddings_path: str, k: int = 5) -> None:
    """Sanity-check: query the index with the first embedding, expect itself at rank 0."""
    index = faiss.read_index(index_path)
    embeddings = np.load(embeddings_path).astype("float32")
    faiss.normalize_L2(embeddings)

    query = embeddings[:1]
    distances, indices = index.search(query, k)
    print(f"\n[VERIFY] Top-{k} results for query[0]:")
    for rank, (dist, idx) in enumerate(zip(distances[0], indices[0])):
        print(f"  rank {rank}: idx={idx:6d}, cosine_sim={dist:.4f}")
    assert indices[0][0] == 0, "Self-retrieval failed — check embeddings!"
    print("[VERIFY] Self-retrieval OK ✓\n")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Build FAISS cosine-similarity index")
    p.add_argument("--embeddings_path", default="index/embeddings.npy")
    p.add_argument("--index_path",      default="index/faiss.index")
    p.add_argument("--use_gpu",  action="store_true", help="Move index to GPU")
    p.add_argument("--use_ivf",  action="store_true", help="Use IVF approximate index")
    p.add_argument("--nlist",    type=int, default=100, help="IVF cluster count")
    p.add_argument("--verify",   action="store_true", help="Run self-retrieval sanity check")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_faiss_index(
        embeddings_path=args.embeddings_path,
        index_path=args.index_path,
        use_gpu=args.use_gpu,
        nlist=args.nlist,
        use_ivf=args.use_ivf,
    )
    if args.verify:
        verify_index(args.index_path, args.embeddings_path)
