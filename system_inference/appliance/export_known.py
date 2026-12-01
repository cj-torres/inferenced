"""Run the installed siglip2 export stage."""
from .recipe_modules import stage


def main(argv=None):
    return stage('siglip2-pillow.v1', 'export').main(argv)


if __name__ == '__main__':
    main()
