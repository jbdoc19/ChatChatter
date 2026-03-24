#!/usr/bin/env python3
"""
Stage 2: Conversation search index

Builds a search index from exported ChatGPT conversations in AllChatFiles/.
It prefers sentence-transformer embeddings when that stack is available and
falls back to a TF-IDF index when the local ML environment is incompatible.
"""

import glob
import importlib.metadata
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
INPUT_FOLDER = BASE_DIR / "AllChatFiles"
INDEX_METADATA_FILE = BASE_DIR / "search_index_metadata.json"
TITLES_FILE = BASE_DIR / "titles.json"
DENSE_EMBEDDINGS_FILE = BASE_DIR / "embeddings.npy"
TFIDF_MATRIX_FILE = BASE_DIR / "tfidf_matrix.npz"
TFIDF_VECTORIZER_FILE = BASE_DIR / "tfidf_vectorizer.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"


def load_all_conversations(folder):
    all_conversations = []
    files = sorted(glob.glob(str(folder / "conversations-*.json")))
    print("Found " + str(len(files)) + " conversation files in " + str(folder))

    if not files:
        print("ERROR: No conversation export files were found.")
        print("Expected files like: " + str(folder / "conversations-000.json"))
        return all_conversations

    for filepath in files:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                all_conversations.extend(data)
            elif isinstance(data, dict):
                all_conversations.append(data)

    print("Total conversations loaded: " + str(len(all_conversations)))
    return all_conversations


def extract_text(conversation):
    text_parts = []
    title = conversation.get("title", "Untitled")
    mapping = conversation.get("mapping", {})

    for msg_data in mapping.values():
        msg = msg_data.get("message")
        if msg is None:
            continue

        content = msg.get("content")
        if content is None:
            continue

        for part in content.get("parts", []):
            if isinstance(part, str):
                text_parts.append(part)

    return title, " ".join(text_parts)


def prepare_corpus():
    conversations = load_all_conversations(INPUT_FOLDER)
    if not conversations:
        return [], []

    print("Extracting text from conversations...")
    titles = []
    texts = []

    for i, conv in enumerate(conversations, 1):
        title, text = extract_text(conv)
        titles.append(title)
        texts.append(text[:3000])
        if i % 500 == 0:
            print("  Extracted " + str(i) + "/" + str(len(conversations)) + "...")

    return titles, texts


def try_load_sentence_transformer():
    torch_version = get_installed_version("torch")
    sentence_transformers_version = get_installed_version("sentence-transformers")

    if sentence_transformers_version is None:
        return None, "sentence-transformers is not installed"

    if torch_version is None:
        return None, "torch is not installed"

    if (
        version_tuple(sentence_transformers_version) >= version_tuple("5.0.0")
        and version_tuple(torch_version) < version_tuple("2.4.0")
    ):
        return None, (
            "installed sentence-transformers version is "
            + sentence_transformers_version
            + " and torch version is "
            + torch_version
            + "; this combination needs torch >= 2.4"
        )

    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:
        return None, "sentence-transformers import failed: " + str(exc)

    try:
        model = SentenceTransformer(MODEL_NAME)
        return model, None
    except Exception as exc:
        return None, "sentence-transformer model load failed: " + str(exc)


def get_installed_version(package_name):
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def version_tuple(version_text):
    parts = []
    for chunk in version_text.split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def build_dense_index(titles, texts, model):
    print("Using backend: sentence-transformers")
    print("Loading model: " + MODEL_NAME)
    print("Generating embeddings for " + str(len(texts)) + " conversations...")
    print("This may take several minutes on the first run.")

    embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
    np.save(DENSE_EMBEDDINGS_FILE, embeddings)

    metadata = {
        "backend": "sentence-transformers",
        "model_name": MODEL_NAME,
        "input_folder": str(INPUT_FOLDER),
        "dense_embeddings_file": str(DENSE_EMBEDDINGS_FILE),
        "titles_file": str(TITLES_FILE),
    }
    save_metadata_and_titles(metadata, titles)

    print("Saved embeddings to " + str(DENSE_EMBEDDINGS_FILE))


def build_tfidf_index(titles, texts, reason):
    print("Using backend: tfidf")
    print("Reason for fallback: " + reason)
    print("Building TF-IDF matrix for " + str(len(texts)) + " conversations...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=50000,
        ngram_range=(1, 2),
    )
    matrix = vectorizer.fit_transform(texts)

    sparse.save_npz(TFIDF_MATRIX_FILE, matrix)
    with open(TFIDF_VECTORIZER_FILE, "wb") as f:
        pickle.dump(vectorizer, f)

    metadata = {
        "backend": "tfidf",
        "reason_for_fallback": reason,
        "input_folder": str(INPUT_FOLDER),
        "tfidf_matrix_file": str(TFIDF_MATRIX_FILE),
        "tfidf_vectorizer_file": str(TFIDF_VECTORIZER_FILE),
        "titles_file": str(TITLES_FILE),
    }
    save_metadata_and_titles(metadata, titles)

    print("Saved TF-IDF matrix to " + str(TFIDF_MATRIX_FILE))
    print("Saved vectorizer to " + str(TFIDF_VECTORIZER_FILE))


def save_metadata_and_titles(metadata, titles):
    with open(TITLES_FILE, "w", encoding="utf-8") as f:
        json.dump(titles, f, ensure_ascii=False)

    with open(INDEX_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("Saved titles to " + str(TITLES_FILE))
    print("Saved metadata to " + str(INDEX_METADATA_FILE))


def build_index():
    titles, texts = prepare_corpus()
    if not titles:
        return

    model, error_message = try_load_sentence_transformer()
    if model is not None:
        build_dense_index(titles, texts, model)
    else:
        build_tfidf_index(titles, texts, error_message)

    print("Build complete. You can now run query mode.")


def load_metadata():
    if not INDEX_METADATA_FILE.exists() or not TITLES_FILE.exists():
        print("ERROR: Search index not found. Run build mode first:")
        print("  python3 stage2_semantic_search.py --mode build")
        return None, None

    with open(INDEX_METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    with open(TITLES_FILE, "r", encoding="utf-8") as f:
        titles = json.load(f)

    return metadata, titles


def run_query(query_text, top_k=10):
    metadata, titles = load_metadata()
    if metadata is None:
        return

    backend = metadata.get("backend")

    if backend == "sentence-transformers":
        embeddings = np.load(DENSE_EMBEDDINGS_FILE)
        model, error_message = try_load_sentence_transformer()
        if model is None:
            print("ERROR: The dense index exists, but the sentence-transformer stack")
            print("cannot be loaded in this environment.")
            print(error_message)
            return

        query_vec = model.encode([query_text])
        scores = np.dot(embeddings, query_vec.T).flatten()
    elif backend == "tfidf":
        matrix = sparse.load_npz(TFIDF_MATRIX_FILE)
        with open(TFIDF_VECTORIZER_FILE, "rb") as f:
            vectorizer = pickle.load(f)
        query_vec = vectorizer.transform([query_text])
        scores = cosine_similarity(query_vec, matrix).flatten()
    else:
        print("ERROR: Unknown search backend in metadata: " + str(backend))
        return

    top_indices = np.argsort(scores)[-top_k:][::-1]

    print("\nBackend: " + str(backend))
    print("Query: " + query_text)
    print("=" * 70)
    for i, idx in enumerate(top_indices):
        score = scores[idx]
        title = titles[idx]
        print(str(i + 1).rjust(2) + ". [" + str(round(float(score), 3)) + "] " + title[:65])


def interactive_mode():
    metadata, _ = load_metadata()
    if metadata is None:
        return

    print("Interactive search mode using backend: " + metadata.get("backend", "unknown"))
    print("Press Ctrl+C to exit.")

    while True:
        try:
            query_text = input("\nEnter query: ").strip()
            if not query_text:
                continue
            run_query(query_text)
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def print_usage():
    print("Usage:")
    print("  Build index (run once):  python3 stage2_semantic_search.py --mode build")
    print("  Interactive search:      python3 stage2_semantic_search.py --mode query")
    print("  Single query:            python3 stage2_semantic_search.py --mode query \"your question here\"")


def main():
    if len(sys.argv) < 3 or sys.argv[1] != "--mode":
        print_usage()
        return

    mode = sys.argv[2]

    if mode == "build":
        build_index()
    elif mode == "query":
        if len(sys.argv) > 3:
            query_text = " ".join(sys.argv[3:])
            run_query(query_text)
        else:
            interactive_mode()
    else:
        print("Unknown mode: " + mode + ". Use 'build' or 'query'.")


if __name__ == "__main__":
    main()
