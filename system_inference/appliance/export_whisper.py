"""Run the installed whisper export stage."""
from .recipe_modules import stage


def main(argv=None):
    return stage('whisper.v1', 'export').main(argv)


if __name__ == '__main__':
    main()
