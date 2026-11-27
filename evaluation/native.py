"""Use the project's translator and prepare legacy VoxNexus GGUF files for it."""

import hashlib
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[1]
ENGINE = REPO / 'build' / 'bin' / ('voxnexus-mt-cli.exe' if sys.platform == 'win32' else 'voxnexus-mt-cli')
STATS = re.compile(rb'^stats: input (\d+) tokens, output (\d+) tokens( \(truncated\))?,', re.MULTILINE)


def gguf_reader(source):
    sys.path.insert(0, str(REPO / 'gguf-py'))
    import gguf

    return gguf.GGUFReader(source)


def legacy_layout(reader):
    if reader.fields['general.architecture'].contents() != 't5gemma2':
        raise ValueError('Expected a T5Gemma2 translation GGUF')
    return any(tensor.name == 'model.encoder.norm.weight' for tensor in reader.tensors)


def repack(reader, config_path, output):
    import gguf
    import numpy as np

    def get(key):
        return reader.fields[key].contents()

    tokenizer = get('t5gemma2.tokenizer_json').encode('utf-8')
    if hashlib.sha256(tokenizer).hexdigest() != get('t5gemma2.tokenizer_json_sha256'):
        raise ValueError('Legacy GGUF embedded tokenizer checksum mismatch')
    if get('general.file_type') != int(gguf.LlamaFileType.MOSTLY_Q4_0):
        raise ValueError('Expected the legacy VoxNexus Q4_0 format')
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp)
        (work / 'config.json').write_text(get('t5gemma2.hf_config'), encoding='utf-8')
        (work / 'tokenizer.json').write_bytes(tokenizer)
        shutil.copyfile(config_path, work / 'tokenizer_config.json')
        metadata_file = work / 'vocab.gguf'
        subprocess.run([sys.executable, str(REPO / 'convert_hf_to_gguf.py'), str(work), '--vocab-only',
                        '--outtype', 'f32', '--outfile', str(metadata_file), '--model-name', 'VoxNexus-MT-0.6B Q4_0'],
                       check=True)
        template = gguf.GGUFReader(metadata_file)
        staged = work / output.name
        writer = gguf.GGUFWriter(staged, 't5gemma2')
        for key, field in template.fields.items():
            if key.startswith('GGUF.') or key in ('general.architecture', 'general.file_type'):
                continue
            subtype = field.types[-1] if field.types[0] == gguf.GGUFValueType.ARRAY else None
            writer.add_key_value(key, field.contents(), field.types[0], sub_type=subtype)
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q4_0)
        writer.add_description('Q4_0 GGUF weights for VoxNexus-MT-0.6B')
        tensor_map = gguf.get_tensor_name_map(gguf.MODEL_ARCH.T5GEMMA2, get('t5gemma2.block_count'))
        tensors = {}
        for tensor in reader.tensors:
            if tensor.name == 'model.encoder.embed_tokens.eoi_embedding':
                continue
            name = tensor_map.get_name(tensor.name, try_suffixes=('.weight',))
            if name is None or name in tensors:
                raise ValueError(f'Invalid native tensor mapping for {tensor.name}')
            data = tensor.data
            if tensor.tensor_type == gguf.GGMLQuantizationType.F32 and tensor.name.endswith('norm.weight'):
                data = data + np.float32(1)
            elif tensor.tensor_type != gguf.GGMLQuantizationType.Q4_0:
                raise ValueError(f'Unexpected legacy tensor type for {tensor.name}')
            tensors[name] = data
            writer.add_tensor(name, data, raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        converted = gguf.GGUFReader(staged)
        if set(tensors) != {tensor.name for tensor in converted.tensors} or any(
                tensor.data.dtype != tensors[tensor.name].dtype
                or not np.array_equal(tensor.data, tensors[tensor.name]) for tensor in converted.tensors):
            raise ValueError('Native GGUF tensor verification failed')
        staged.replace(output)


class NativeTranslator:
    def __init__(self, args, model_path, engine):
        self.command = [str(engine), '--model', str(model_path), '--threads', str(args.cpu_threads),
                        '--threads-batch', str(args.cpu_threads), '--max-input-tokens', str(args.max_input_tokens),
                        '--max-output-tokens', str(args.max_new_tokens), '--repetition-penalty', '1.0',
                        '--n-gpu-layers', '-1' if args.device == 'cuda' else '0', '--output-nul', '--stats']

    def generate(self, rows):
        source, target = rows[0]['source_language'], rows[0]['target_language']
        texts = [row['source_text'].replace('\r', ' ').replace('\n', ' ') for row in rows]
        if any('\x00' in text or not text.strip() for text in texts):
            raise ValueError('The CLI expects nonempty text without NUL bytes')
        command = self.command + ['--source', source, '--target', target]
        result = subprocess.run(command, input=('\n'.join(texts) + '\n').encode('utf-8'), capture_output=True)
        if result.returncode:
            raise RuntimeError(f'VoxNexus CLI failed for {source} -> {target}: {result.stderr.decode("utf-8", errors="replace")}')
        records = result.stdout.split(b'\x00')
        if len(records) != len(rows) + 1 or records[-1]:
            raise ValueError(f'Expected {len(rows)} NUL-terminated translations for {source} -> {target}')
        stats = STATS.findall(result.stderr)
        if len(stats) != len(rows):
            raise ValueError(f'Expected {len(rows)} CLI stats records for {source} -> {target}, got {len(stats)}')
        return [dict(row, hypothesis=output.decode('utf-8'), source_tokens=int(n_input),
                     generated_tokens=int(n_output), hit_max_new_tokens=bool(truncated))
                for row, output, (n_input, n_output, truncated) in zip(rows, records[:-1], stats, strict=True)]
