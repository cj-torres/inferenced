"""Original deterministic inputs covering the public text-embedding contract."""


def cases(max_tokens):
    near_limit = "river " * (max_tokens - 2)
    over_limit = near_limit + "over the river and through the woods"
    return [
        ("single", "document", ["The library opens early."]),
        ("retrieval-query", "query", ["When does the library open?", "replacing a flat tire"]),
        ("retrieval-document", "document", ["When does the library open?", "replacing a flat tire"]),
        ("mixed-length-batch", "document", [
            "A child reads a book.", "A young reader sits with a novel.",
            "The spacecraft entered a new orbit.", ""]),
        ("unicode", "query", ["  CAFÉ, déjà vu!  ", "中文 日本語 한국어", "coöperate—naïve 🙂", "[MASK]"]),
        ("length-limit", "document", [near_limit, over_limit]),
        ("query-length-limit", "query", [over_limit]),
    ]
