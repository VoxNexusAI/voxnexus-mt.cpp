#!/usr/bin/env python3
# Content digests of a GGUF file: tensors (name, type, shape, data), weights (the tensor data only, independent of
# names and order) and metadata (key/values). Equal tensor digests mean the same weights, whatever the metadata.
# usage: gguf_digest.py FILE...
import hashlib
import json
import logging
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'gguf-py'))
from gguf import GGUFReader  # noqa: E402

log = logging.getLogger('gguf_digest')


def field_value(field):
    if not field.types:
        return None
    if field.types[0].name == 'ARRAY':
        return [field.parts[i].tolist() if field.types[-1].name != 'STRING' else bytes(field.parts[i]).decode('utf-8', 'replace')
                for i in field.data]
    if field.types[0].name == 'STRING':
        return bytes(field.parts[field.data[0]]).decode('utf-8', 'replace')
    return field.parts[field.data[0]].tolist()


def digests(path):
    reader = GGUFReader(str(path))
    tensors = hashlib.sha256()
    weights = []
    for t in reader.tensors:
        weights.append(hashlib.sha256(t.data.tobytes()).hexdigest())
        tensors.update(t.name.encode() + b'\0' + t.tensor_type.name.encode() + b'\0')
        tensors.update(json.dumps([int(d) for d in t.shape]).encode() + b'\0')
        tensors.update(t.data.tobytes())
    meta = {name: field_value(field) for name, field in reader.fields.items() if not name.startswith('GGUF.')}
    metadata = hashlib.sha256(json.dumps(meta, sort_keys=True, ensure_ascii=True, default=str).encode()).hexdigest()
    return {'tensors': tensors.hexdigest(), 'weights': hashlib.sha256(''.join(sorted(weights)).encode()).hexdigest(),
            'metadata': metadata, 'n_tensors': len(reader.tensors)}


def main():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    for arg in sys.argv[1:]:
        log.info('%s %s', json.dumps(digests(pathlib.Path(arg))), arg)


if __name__ == '__main__':
    main()
