"""Adapt the pinned Tencent STQ1 GGUF header to the public STQ1_0 loader."""

from collections import Counter
from pathlib import Path
import shutil
import struct
import tempfile


def header_positions(stream):
    def read_u32():
        return struct.unpack('<I', stream.read(4))[0]

    def read_u64():
        return struct.unpack('<Q', stream.read(8))[0]

    def read_string():
        return stream.read(read_u64())

    if stream.read(4) != b'GGUF' or read_u32() != 3:
        raise ValueError('Expected a little-endian GGUF v3 file')
    n_tensors, n_metadata = read_u64(), read_u64()
    widths = (1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8)
    alignment = 32
    architecture = file_type = None
    for _ in range(n_metadata):
        key, kind = read_string(), read_u32()
        if key == b'general.file_type' and kind == 4:
            pos = stream.tell()
            file_type = pos, read_u32()
        elif key == b'general.architecture' and kind == 8:
            architecture = read_string()
        elif key == b'general.alignment' and kind == 4:
            alignment = read_u32()
        elif kind == 8:
            read_string()
        elif kind == 9:
            item_kind, count = read_u32(), read_u64()
            if item_kind == 8:
                for _ in range(count):
                    read_string()
            else:
                stream.seek(widths[item_kind] * count, 1)
        else:
            stream.seek(widths[kind], 1)

    types = Counter()
    stq_positions = []
    for _ in range(n_tensors):
        read_string()
        dimensions = read_u32()
        stream.seek(dimensions * 8, 1)
        pos = stream.tell()
        kind = read_u32()
        types[kind] += 1
        if kind == 42:
            stq_positions.append(pos)
        stream.seek(8, 1)

    if (architecture != b'hunyuan-dense' or file_type is None or file_type[1] != 41
            or types != {0: 129, 14: 1, 42: 224}):
        raise ValueError('Unexpected GGUF header for the pinned Tencent 1.25bit file')
    data_start = ((stream.tell() + alignment - 1) // alignment) * alignment
    return file_type[0], stq_positions, data_start


def compatible_gguf(model, cache, spec):
    from evaluate import digest

    expected = spec['metadata_copy_sha256']
    output = cache / 'hy-mt2-gguf' / expected / 'Hy-MT2-1.8B-1.25Bit.gguf'
    if output.is_file() and digest(output) == expected:
        return output

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage, model.open('rb') as source:
        file_type, tensor_types, data_start = header_positions(source)
        source.seek(0)
        header = bytearray(source.read(data_start))
        # Only the format IDs move. The tensor offsets and payload bytes are copied unchanged.
        struct.pack_into('<I', header, file_type, 42)
        for pos in tensor_types:
            struct.pack_into('<I', header, pos, 43)
        staged = Path(stage) / output.name
        with staged.open('wb') as stream:
            stream.write(header)
            shutil.copyfileobj(source, stream, 8 << 20)
        if digest(staged) != expected:
            raise ValueError('Unexpected SHA256 for the STQ1-compatible metadata copy')
        staged.replace(output)
    return output
