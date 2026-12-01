"""Dispatch independent source-checkpoint references to the selected recipe wheel."""
import argparse

from .recipe_modules import stage
from . import florence, clap, ctc_asr, visual_models
from .recipes import RECIPES
from . import whisper_models
from . import text_rerankers
from .causal_lm import PROFILES as CAUSAL_LMS
from .masked_lm import CHECKPOINTS as MASKED_LMS
from .text_encoders import KINDS as TEXT_ENCODERS


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['siglip2', 'siglip2-pillow', florence.KIND, clap.KIND, *ctc_asr.PROFILES, *visual_models.PROFILES, *whisper_models.KINDS, *CAUSAL_LMS, *MASKED_LMS, *TEXT_ENCODERS, *text_rerankers.KINDS])
    parser.add_argument('--source', required=True)
    parser.add_argument('--fixtures', help='Override the fixtures packaged for this model class')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.fixtures is None and args.kind not in (florence.KIND, clap.KIND, *ctc_asr.PROFILES, *CAUSAL_LMS, *MASKED_LMS) and args.kind not in whisper_models.KINDS and args.kind not in (*TEXT_ENCODERS, *text_rerankers.KINDS):
        parser.error('--fixtures is required for this model class')
    return stage(RECIPES[args.kind]['recipe'], 'reference').run(args)


if __name__ == '__main__':
    main()
