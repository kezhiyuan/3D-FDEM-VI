from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil
from package_common import ROOT, read, sha, OPERATOR_HINT


def normalize(value, source_root):
    if isinstance(value, dict):
        return {normalize(k, source_root): normalize(v, source_root) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize(v, source_root) for v in value]
    if isinstance(value, str) and re.match(r'^[A-Za-z]:[\\/]', value):
        try:
            return 'archive-relative/' + Path(value).resolve().relative_to(source_root).as_posix()
        except ValueError:
            marker = '/' + source_root.name + '/'
            normalized = value.replace('\\', '/')
            if marker in normalized:
                return 'archive-relative/' + normalized.split(marker, 1)[1]
            return 'external-archive/' + normalized.rsplit('/', 1)[-1]
    return value


def copy_input(item, source_root, mapping):
    name = item['destination']
    source = (source_root / mapping.get('source', name)).resolve()
    target = (ROOT / name).resolve()
    if not source.is_relative_to(source_root) or not target.is_relative_to(ROOT):
        raise ValueError('Path escapes its root')
    expected = item['destination_sha256']
    if target.exists():
        if sha(target) != expected:
            raise FileExistsError('Different existing input: ' + name)
        return False
    if not source.is_file():
        hint = ' ' + OPERATOR_HINT if name.startswith('weights/') else ''
        raise FileNotFoundError('Missing input: ' + name + '.' + hint)
    digest = sha(source)
    data = None
    if digest != expected:
        if digest != mapping.get('source_sha256') or mapping.get('transformation') != 'normalize_json_provenance_paths':
            raise ValueError('Input digest mismatch: ' + name)
        obj = normalize(read(source), source_root)
        data = (json.dumps(obj, ensure_ascii=False, indent=2) + '\n').encode('utf8')
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Prepared input digest mismatch: ' + name)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as output:
        if data is None:
            with source.open('rb') as stream:
                shutil.copyfileobj(stream, output)
        else:
            output.write(data)
    if sha(target) != expected:
        raise ValueError('Copied input digest mismatch: ' + name)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True, help='Folder containing data/ and weights/')
    parser.add_argument('--source-map', type=Path, help='Optional local mapping for an older layout. Keep the original root folder name for field JSON files.')
    parser.add_argument('--case', choices=['staggered', 'ovid', 'orkdalen', 'all'], default='all')
    parser.add_argument('--include-large', action='store_true')
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    mappings = {x['destination']: x for x in read(args.source_map)['files']} if args.source_map else {}
    copied = []
    for item in read(ROOT / 'inputs_to_copy.json')['files']:
        if args.case != 'all' and item['case'] not in (args.case, 'shared'):
            continue
        if item.get('large_artifact') and not args.include_large:
            continue
        name = item['destination']
        if copy_input(item, source_root, mappings.get(name, {})):
            copied.append(name)
    print(json.dumps({'copied': copied, 'large_files_included': args.include_large}, ensure_ascii=False))


if __name__ == '__main__':
    main()
