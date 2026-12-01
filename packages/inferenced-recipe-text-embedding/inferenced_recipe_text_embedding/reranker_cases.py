"""Deterministic text inputs also used by the original checkpoint reference."""


def cases():
    return [
        ('ranked', 'What is the capital of France?', ['The capital of France is Paris.', 'Bananas are bananas.',
                 'Berlin is the capital of Germany.', 'The capital of France is Paris.', '']),
        ('multilingual', 'What do bees make?', ['Les abeilles fabriquent du miel.', '蜜蜂酿造蜂蜜。', 'Graphite conducts electricity.']),
        ('empty-query', '', ['A short sentence.']),
        ('truncation', 'river ' * 350, ['hill ' * 330, 'water']),
    ]
