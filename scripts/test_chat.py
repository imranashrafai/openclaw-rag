from backend.rag.rag_pipeline import ask

if __name__ == "__main__":
    while True:
        q = input("\nAsk OpenClaw: ")
        result = ask(q)

        print("\nANSWER:\n", result["answer"])
        print("\nSOURCES:\n", result["sources"])