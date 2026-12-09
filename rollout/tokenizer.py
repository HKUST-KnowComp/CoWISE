"""Read SFT tokenizer exports across the installed Transformers 4/5 runtimes."""
import json
from pathlib import Path


def load_tokenizer(path):
    import transformers
    config = json.loads((Path(path) / 'tokenizer_config.json').read_text())
    extras = config.get('extra_special_tokens')
    options = {}
    if int(transformers.__version__.split('.')[0]) < 5 and isinstance(extras, list):
        # V5 stores additional special tokens here; V4 expects this field to be
        # a named-token mapping. Retain every token, using V4's list field.
        tokens = list(dict.fromkeys(config.get('additional_special_tokens', []) + extras))
        options = dict(extra_special_tokens={}, additional_special_tokens=tokens)
    return transformers.AutoTokenizer.from_pretrained(path, local_files_only=True, **options)
