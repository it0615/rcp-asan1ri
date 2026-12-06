import os

NAMES = frozenset({'narrator_release', 'scene_followup_only', 'scene_tied_documents',
                   'anchor_row', 'adjacent_utterances', 'graph_off',
                   'quick_replies', 'story_variety', 'elaborate_previous', 'plain_wording',
                   'retry_unfinished', 'starter_answers'})


def active():
    raw = os.environ.get('ASAN_VISITOR_SWITCHES', '')
    names = {part.strip() for part in raw.split(',') if part.strip()}
    unknown = sorted(names - NAMES)
    if unknown:
        raise ValueError('unknown visitor switch: ' + ', '.join(unknown))
    return sorted(names)


def enabled(name):
    if name not in NAMES:
        raise ValueError('unknown visitor switch: ' + name)
    return name in active()
