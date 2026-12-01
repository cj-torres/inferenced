"""Run the installed qwen3vl reference stage."""
from .recipe_modules import stage


def main(argv=None):
    return stage('qwen3vl.v1', 'reference').main(argv)


if __name__ == '__main__':
    main()
