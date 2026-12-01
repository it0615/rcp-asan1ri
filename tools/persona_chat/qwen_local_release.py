"""Prepare a private Qwen-only release while preserving the active retrieval snapshot.

Preparation reads JSON and hashes files. It never imports or starts model runtimes,
changes the active release pointer, or reads an API credential from the environment.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / 'output/qwen-only-ablation-20261110/manifest.json'
DEFAULT_OUTPUT = PROJECT_ROOT / 'output/qwen-local-service-20261110/prepared-config.json'
DEFAULT_RELEASE_ID = 'qwen-local-service-20261110'
OPENAI_CONFIG_KEYS = ('openai_generation', 'openai_api_key', 'OPENAI_API_KEY')
RETRIEVAL_KEYS = (
    'memory_data_path', 'expected_memory_data_sha256',
    'memory_index_path', 'expected_memory_index_sha256',
    'embedding_backend', 'embedding_model_path', 'embedding_revision',
    'graphrag_graph_path', 'expected_graphrag_graph_sha256',
    'hierarchy_overlay_path', 'expected_hierarchy_overlay_sha256',
    'retrieval_structure', 'persona_profiles_path', 'expected_persona_profiles_sha256',
    'expected_manifest_sha256', 'verified_media_cache_path',
    'expected_media_cache_receipt_sha256',
)
MODEL_KEYS = ('model_path', 'comparison_model_path', 'verifier_model_path')


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_source_fingerprint(source_root=None):
    """Use the exact file-map algorithm enforced by create_app/openai_release."""
    source = Path(source_root) if source_root is not None else Path(__file__).parent
    files = {
        'tools/persona_chat/' + p.relative_to(source).as_posix(): _sha256(p)
        for p in source.rglob('*')
        if p.is_file() and '__pycache__' not in p.relative_to(source).parts
    }
    return hashlib.sha256(json.dumps(
        files, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
    ).encode()).hexdigest()


def _load_object(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('release JSON object required')
    return value


def _private_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def prepare_config(pointer_path, output_path=DEFAULT_OUTPUT, *,
                   ablation_manifest_path=DEFAULT_MANIFEST, receipt_path=None,
                   runtime_source_root=None, release_id=DEFAULT_RELEASE_ID):
    """Copy the active private config, replace language-model roles, and seal pins.

    Both new files use exclusive creation. Every unrelated source field, including
    access/privacy flags, retrieval paths, and media-cache pins, stays unchanged.
    The receipt contains only allowlisted provenance and aggregate file hashes.
    """
    pointer_path = Path(pointer_path).resolve()
    # Keep a final symlink visible so a dangling link cannot redirect a new file.
    output_path = Path(os.path.abspath(output_path))
    ablation_manifest_path = Path(ablation_manifest_path).resolve()
    receipt_path = (Path(os.path.abspath(receipt_path)) if receipt_path is not None
                    else output_path.with_name('release-receipt.json'))
    pointer = _load_object(pointer_path)
    source_path = Path(pointer['config_path'])
    if not source_path.is_absolute():
        # Project pointers historically use project-relative paths.
        source_path = (pointer_path.parent.parent / source_path).resolve()
    else:
        source_path = source_path.resolve()
    protected = {pointer_path, source_path, ablation_manifest_path}
    if output_path.resolve() in protected or receipt_path.resolve() in protected or output_path.resolve() == receipt_path.resolve():
        raise ValueError('new release paths must differ from source files')
    if output_path.exists() or output_path.is_symlink() or receipt_path.exists() or receipt_path.is_symlink():
        raise FileExistsError('new release file already exists')
    source = _load_object(source_path)
    if source.get('graph_persona_mode') is not True or source.get('conversational_mode') is not True:
        raise ValueError('conversational graph persona release required')
    if source.get('embedding_backend') != 'gemma2':
        raise ValueError('existing EmbeddingGemma2 retrieval required')
    required = (
        'secret', 'access_code', 'origins', 'allowed_hosts', 'secure_cookie',
        'memory_data_path', 'expected_memory_data_sha256',
        'memory_index_path', 'expected_memory_index_sha256',
        'embedding_model_path', 'embedding_revision',
        'graphrag_graph_path', 'expected_graphrag_graph_sha256',
        'persona_profiles_path', 'expected_persona_profiles_sha256',
    )
    if any(k not in source or source[k] is None for k in required):
        raise ValueError('incomplete active release configuration')
    if source.get('direct_source_fact_delivery') is not True:
        raise ValueError('raw source fact delivery required')
    manifest = _load_object(ablation_manifest_path)
    pinned_model = manifest.get('safe_config', {}).get('comparison_model_path')
    if not isinstance(pinned_model, str) or not pinned_model.strip():
        raise ValueError('pinned Qwen model missing from ablation manifest')
    model_path = Path(pinned_model)
    if not model_path.is_absolute() or not model_path.is_dir():
        raise ValueError('absolute local Qwen model directory required')
    model_config_path = model_path / 'config.json'
    model_config = _load_object(model_config_path)
    model_type = model_config.get('model_type', '')
    text_type = model_config.get('text_config', {}).get('model_type', '')
    if not any(isinstance(t, str) and t.startswith('qwen') for t in (model_type, text_type)):
        raise ValueError('pinned language model must be Qwen')
    if model_config.get('quantization', {}).get('bits') != 4:
        raise ValueError('pinned Qwen 4-bit model required')
    if not isinstance(release_id, str) or not release_id.strip():
        raise ValueError('release identifier required')
    config = copy.deepcopy(source)
    for key in OPENAI_CONFIG_KEYS:
        config.pop(key, None)
    config.update(
        local_language_model_mode='qwen_only', api_only_mode=False,
        query_embedding_device='cpu', runtime_release_id=release_id,
        expected_runtime_source_sha256=runtime_source_fingerprint(runtime_source_root),
    )
    config.update({key: pinned_model for key in MODEL_KEYS})
    _private_json(output_path, config)
    receipt = {
        'version': 1,
        'release': release_id,
        'status': 'prepared_not_started',
        'config_path': str(output_path),
        'config_sha256': _sha256(output_path),
        'source_pointer_sha256': _sha256(pointer_path),
        'source_config_sha256': _sha256(source_path),
        'ablation_manifest_sha256': _sha256(ablation_manifest_path),
        'runtime_source_sha256': config['expected_runtime_source_sha256'],
        'local_language_model_mode': 'qwen_only',
        'api_only_mode': False,
        'api_key_required': False,
        'query_embedding_device': 'cpu',
        'model_roles': {role: pinned_model for role in ('selector', 'router', 'planner', 'generator', 'verifier')},
        'model_config_sha256': _sha256(model_config_path),
        'retrieval': {key: source[key] for key in RETRIEVAL_KEYS if key in source},
        'existing_retrieval_preserved': True,
        'existing_access_privacy_settings_preserved': True,
        'active_pointer_modified': False,
        'model_runtime_started': False,
    }
    try:
        _private_json(receipt_path, receipt)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pointer', default=str(PROJECT_ROOT / 'config/local-chatbot-release.json'))
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--ablation-manifest', default=str(DEFAULT_MANIFEST))
    parser.add_argument('--receipt')
    parser.add_argument('--release-id', default=DEFAULT_RELEASE_ID)
    args = parser.parse_args()
    path = prepare_config(
        args.pointer, args.output, ablation_manifest_path=args.ablation_manifest,
        receipt_path=args.receipt, release_id=args.release_id,
    )
    print('Prepared private Qwen-only configuration:', path)
    print('The active pointer and service were not changed.')


if __name__ == '__main__':
    main()
