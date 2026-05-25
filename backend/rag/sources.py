def get_sources(route: str):
    mapping = {
        "debugging_error": ["github", "reddit"],
        "feature_explanation": ["github", "reddit", "docs"],
        "performance_optimization": ["github", "reddit"],
        "general_knowledge": ["github", "reddit", "docs"],
    }
    return mapping.get(route, ["github", "reddit"])
