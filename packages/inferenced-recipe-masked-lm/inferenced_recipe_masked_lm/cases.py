"""Natural masked-token queries used for original checkpoint comparisons."""


def cases(mask):
    return [
        (f'The sky is {mask} today.', ['blue', 'red', 'green']),
        (f'{mask} is a number.', ['One', 'Two', 'Three']),
        (f'The café is {mask} here.', ['near', 'not', 'open', 'near']),
        ('one ' * 119 + mask + ' today.', ['two', 'one']),
    ]
