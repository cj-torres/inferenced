"""Programmatically drawn caption qualification images."""
from PIL import Image, ImageDraw


def cases():
    grid = Image.new('RGB', (256,192), 'white')
    pen = ImageDraw.Draw(grid)
    for y in range(6):
        for x in range(8):
            if (x+y)%2 == 0:
                pen.rectangle((32*x,32*y,32*x+31,32*y+31), fill='black')
    yield 'checkerboard', grid
    field = Image.new('RGB', (300,200), '#76b5e4')
    pen = ImageDraw.Draw(field)
    pen.ellipse((200,18,254,72), fill='#ffdf47')
    pen.rectangle((0,142,299,199), fill='#39a73f')
    pen.polygon([(20,142),(125,35),(210,142)], fill='#725849')
    yield 'mountain', field
