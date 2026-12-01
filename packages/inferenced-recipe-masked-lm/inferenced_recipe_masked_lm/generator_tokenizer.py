"""The generator's original SentencePiece vocabulary with its appended mask ID."""
import sentencepiece


class GeneratorTokenizer:
    def __init__(self, path):
        self.processor = sentencepiece.SentencePieceProcessor(model_file=str(path))
        self.mask_id = self.processor.get_piece_size()
        if self.mask_id != 250101 or [self.processor.id_to_piece(i) for i in range(4)] != ['[PAD]', '[CLS]', '[SEP]', '[UNK]']:
            raise ValueError('Unexpected multilingual generator vocabulary')

    def ids(self, text):
        # Training selected a position after tokenization. The natural API
        # exposes that position as a marker between SentencePiece spans.
        spans = text.split('[MASK]')
        ids = [1]
        for index, span in enumerate(spans):
            if index:
                ids.append(self.mask_id)
            if span:
                ids.extend(self.processor.encode(span, out_type=int))
        ids.append(2)
        return ids
