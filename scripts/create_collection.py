from backend.ingestion.qdrant_index import collection_point_count, ensure_collection


def main():
    created = ensure_collection()
    count = collection_point_count()

    if created:
        print("Collection ensured")
    else:
        print("Collection not created in this environment")

    if count is None:
        print("Collection point count unavailable")
    else:
        print(f"Collection point count: {count}")


if __name__ == "__main__":
    main()

