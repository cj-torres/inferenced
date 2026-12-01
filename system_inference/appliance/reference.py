"""Dispatch independent source-checkpoint references to the selected recipe wheel."""
import argparse

from .recipe_modules import stage
from .recipes import RECIPES


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['siglip2', 'siglip2-pillow', 'whisper'])
    parser.add_argument('--source', required=True)
    parser.add_argument('--fixtures', help='Override the fixtures packaged for this model class')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.fixtures is None and args.kind != 'whisper':
        parser.error('--fixtures is required for this model class')
    return stage(RECIPES[args.kind]['recipe'], 'reference').run(args)


if __name__ == '__main__':
    main()
