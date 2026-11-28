"""See embeddings in action with the real model (downloads it on the first run).

Usage (from the backend folder):
    python -m app.rag.check_embeddings
"""
import time

from app.ingestion import embedding

QUERY = "lost circulation"
PASSAGES = [
    "Drilling fluid losses to the formation were observed at 700 m MD, with the pit volume dropping steadily.",
    "Total loss of returns was recorded while drilling; a lost circulation pill was spotted.",
    "Mud pump failure caused a delay while the pump was repaired.",
    "Dark grey, fissile shale, firm to moderately hard, with occasional silty laminations.",
]


def main() -> None:
    embedder = embedding.get_embedder()
    started = time.perf_counter()
    query_vector = embedder.embed_query(QUERY)  # first call loads the model
    print(f"Model: {embedder.model_name} on {embedder.device_name}")
    print(f"Vector length: {len(query_vector)}; load + first query: {time.perf_counter() - started:.1f}s\n")

    started = time.perf_counter()
    vectors = embedder.embed_documents(PASSAGES)
    print(f"Embedded {len(PASSAGES)} passages in {(time.perf_counter() - started) * 1000:.0f} ms\n")

    print(f'Similarity to the question "{QUERY}" (1.0 = identical meaning):')
    for passage, vector in zip(PASSAGES, vectors):
        similarity = sum(a * b for a, b in zip(query_vector, vector))  # vectors have length 1
        print(f"  {similarity:.3f}  {passage[:75]}")


if __name__ == "__main__":
    main()