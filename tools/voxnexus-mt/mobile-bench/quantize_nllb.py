#!/usr/bin/env python3
# 4-bit weights for an ONNX export of NLLB-200 (encoder, decoder, decoder with past) on ONNX Runtime:
# MatMul with constant weights -> MatMulNBits and the token embedding Gather -> GatherBlockQuantized, block 32, symmetric,
# accuracy level 4 (int8 activations), the analogue of llama.cpp Q4_0 with Q8_0 activations. The decoders are merged after
# quantization (the fp32 merge exceeds the 2 GB protobuf limit). Also writes vocab.json (token id -> piece) for the runner.
# usage: quantize_nllb.py EXPORT_DIR HF_DIR OUT_DIR
import hashlib
import json
import logging
import pathlib
import shutil
import sys

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from optimum.onnx import merge_decoders
from transformers import AutoTokenizer

BLOCK = 32
ACCURACY = 4
MIN_GATHER = 1 << 24  # only the token embedding (vocab x d_model) is quantized, not the sinusoidal position table

log = logging.getLogger('quantize_nllb')


def graphs(g):
    yield g
    for n in g.node:
        for a in n.attribute:
            if a.type == onnx.AttributeProto.GRAPH:
                yield from graphs(a.g)
            for sub in a.graphs:
                yield from graphs(sub)


def op_counts(model):
    counts = {}
    for g in graphs(model.graph):
        for n in g.node:
            counts[n.op_type] = counts.get(n.op_type, 0) + 1
    return dict(sorted(counts.items()))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights_digest(models):
    """sha256 over the sorted hashes of all initializers: equal for equal weights, whatever the node and tensor names"""
    parts = []
    for model in models:
        for g in graphs(model.graph):
            for t in g.initializer:
                parts.append(hashlib.sha256(numpy_helper.to_array(t).tobytes()).hexdigest())
    return hashlib.sha256(''.join(sorted(parts)).encode()).hexdigest()


def main():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    src, hf, dst = (pathlib.Path(a) for a in sys.argv[1:4])
    parts = dst / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    report = {'block_size': BLOCK, 'is_symmetric': True, 'accuracy_level': ACCURACY, 'quantized': {}, 'files': {},
              'merge': 'optimum.onnx.merge_decoders(strict=False) of the quantized decoder and decoder_with_past'}
    for name in ('encoder_model.onnx', 'decoder_model.onnx', 'decoder_with_past_model.onnx'):
        model = onnx.load(str(src / name))
        sizes = {}
        for g in graphs(model.graph):
            for t in g.initializer:
                sizes[t.name] = int(np.prod(t.dims)) if t.dims else 1
        exclude = [n.name for g in graphs(model.graph) for n in g.node if n.op_type == 'Gather' and sizes.get(n.input[0], 0) < MIN_GATHER]
        before = op_counts(model)
        axes = (('MatMul', 0), ('Gather', 1))
        cfg = DefaultWeightOnlyQuantConfig(block_size=BLOCK, is_symmetric=True, accuracy_level=ACCURACY,
                                           op_types_to_quantize=('MatMul', 'Gather'), quant_axes=axes)
        q = MatMulNBitsQuantizer(model, block_size=BLOCK, is_symmetric=True, accuracy_level=ACCURACY, nodes_to_exclude=exclude,
                                 op_types_to_quantize=('MatMul', 'Gather'), quant_axes=axes, algo_config=cfg)
        q.process()
        out = (dst if name == 'encoder_model.onnx' else parts) / name
        q.model.save_model_to_file(str(out), use_external_data_format=False)
        after = op_counts(onnx.load(str(out), load_external_data=False))
        report['quantized'][name] = {'ops_before': before, 'ops_after': after, 'gather_excluded': len(exclude)}
        log.info('%s: MatMulNBits %d, GatherBlockQuantized %d, MatMul left %d', name, after.get('MatMulNBits', 0),
                 after.get('GatherBlockQuantized', 0), after.get('MatMul', 0))
    merge_decoders(str(parts / 'decoder_model.onnx'), str(parts / 'decoder_with_past_model.onnx'),
                   save_path=str(dst / 'decoder_model_merged.onnx'), strict=False)
    shutil.rmtree(parts)

    tok = AutoTokenizer.from_pretrained(str(hf))
    vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
    (dst / 'vocab.json').write_text(json.dumps(vocab, ensure_ascii=False), encoding='utf-8')
    shutil.copyfile(hf / 'sentencepiece.bpe.model', dst / 'sentencepiece.bpe.model')
    models = [onnx.load(str(dst / n)) for n in ('encoder_model.onnx', 'decoder_model_merged.onnx')]
    for name in ('encoder_model.onnx', 'decoder_model_merged.onnx', 'vocab.json', 'sentencepiece.bpe.model'):
        report['files'][name] = {'sha256': sha256(dst / name), 'bytes': (dst / name).stat().st_size}
    report['weights_digest'] = weights_digest(models)
    report['vocab_size'] = len(vocab)
    (dst / 'quantization.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
