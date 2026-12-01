"""Native/ONNX prompt fixtures for greedy decoder qualification."""
CASES = [('The capital of France is', 4), ('Finish the sequence: one, two,', 3), ('A café in Paris', 2)]


T5_CASES = [
    ('translate English to German: The house is blue.', 32),
    ('translate English to French: Good morning.', 32),
    ('summarize: The city introduced two new bus routes. The buses run every day, including weekends.', 12),
    ('The dog chased the <extra_id_0> across the yard.', 12),
    ('translate English to German: A little cat.', 1),
]
