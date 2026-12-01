"""Derive a private opt-in config without rewriting the frozen local release."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def prepare_config(pointer_path, output_path, *, model='gpt-6-luna'):
    from .openai_generation import ResponsesGenerator
    ResponsesGenerator({'model': model})  # Validate without reading/sending a key.
    pointer = json.loads(Path(pointer_path).read_text())
    config = json.loads(Path(pointer['config_path']).read_text())
    if config.get('graph_persona_mode') is not True:
        raise ValueError('graph persona release required')
    source = Path(__file__).parent
    files = {'tools/persona_chat/' + p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in source.rglob('*') if p.is_file() and '__pycache__' not in p.relative_to(source).parts}
    pin = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    config.update(openai_generation={'model': model, 'timeout_seconds': 60, 'max_output_tokens': 2048, 'reasoning_effort': 'none'},
                  expected_runtime_source_sha256=pin,
                  runtime_release_id=config.get('runtime_release_id', 'local') + '-openai-20261109')
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Exclusive create prevents overwriting the original secret-bearing config.
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pointer', default='config/local-chatbot-release.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default='gpt-6-luna')
    args = parser.parse_args()
    path = prepare_config(args.pointer, args.output, model=args.model)
    print('Created private OpenAI-enabled configuration:', path)


if __name__ == '__main__':
    main()
