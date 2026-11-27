"""Generate translations with the pinned Transformers competitor models."""

from copy import deepcopy
import hashlib
import json


class PresencePenalty:
    def __init__(self, width, penalty):
        self.width = width
        self.penalty = penalty

    def __call__(self, input_ids, scores):
        import torch

        seen = torch.zeros_like(scores, dtype=torch.bool)
        seen.scatter_(1, input_ids[:, self.width:], True)
        return scores - self.penalty * seen


def batch_sizes(protocol, override):
    settings = protocol['generation']
    if protocol['adapter'] == 'hy-mt3-chat':
        # The evaluation seeds Transformers separately for each Hy-MT3 segment.
        return {'flores': 1, 'wmt24pp': 1}
    batch_size = settings['batch_size']
    return {'flores': override or batch_size,
            'wmt24pp': override or min(batch_size, protocol.get('wmt_max_batch_size', batch_size))}


class HFCompetitorTranslator:
    def __init__(self, args, weight, spec):
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = args.device
        self.torch = torch
        self.protocol = spec['protocol']
        self.settings = settings = self.protocol['generation']
        self.adapter = self.protocol['adapter']
        self.seq2seq = self.adapter == 'nllb-encoder-decoder'
        self.segment_seed = self.adapter == 'hy-mt3-chat'
        self.batch_sizes = batch_sizes(self.protocol, args.batch_size)
        torch.set_num_threads(args.cpu_threads)
        custom_code = self.adapter == 'plamo3-pfml3'
        if self.seq2seq:
            loader = AutoModelForSeq2SeqLM
        elif self.adapter in ('qwen35-chat-nothink', 'translategemma-structured'):
            loader = AutoModelForImageTextToText
        else:
            loader = AutoModelForCausalLM
        options = dict(local_files_only=True, trust_remote_code=custom_code,
                       use_safetensors=not any(name.endswith('.bin') for name in spec['files_sha256']),
                       dtype=getattr(torch, settings.get('dtype', settings.get('precision', 'bfloat16'))))
        if 'attn_implementation' in settings:
            options['attn_implementation'] = settings['attn_implementation']
        self.model = loader.from_pretrained(weight, **options).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(
            weight, local_files_only=True, trust_remote_code=custom_code,
            padding_side='right' if self.seq2seq else 'left')
        self.config = deepcopy(self.model.generation_config)
        for key in ('do_sample', 'num_beams', 'max_new_tokens', 'temperature', 'top_p', 'top_k',
                    'repetition_penalty', 'eos_token_id', 'pad_token_id', 'use_cache', 'num_return_sequences'):
            if key in settings:
                setattr(self.config, key, settings[key])
        if not self.config.do_sample:
            self.config.temperature = self.config.top_p = self.config.top_k = None
        if self.adapter in ('milmmt-raw', 'tower-chat', 'translategemma-structured'):
            self.config.cache_implementation = 'dynamic'
        if self.segment_seed:
            self.config.pad_token_id = self.config.eos_token_id
            if self.tokenizer.eos_token_id != self.config.eos_token_id:
                raise ValueError('Unexpected Hy-MT3 end-of-sequence token')
        if self.tokenizer.pad_token_id is None:
            pad = self.config.pad_token_id
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id if pad is None else pad

    def encode(self, row):
        tokenizer = self.tokenizer
        source, target, text = (row[key] for key in ('source_language', 'target_language', 'source_text'))
        adapter = self.adapter
        if self.seq2seq:
            tokenizer.src_lang = source
            return text, tokenizer.encode(text, add_special_tokens=True)
        options = {}
        names = self.protocol.get('official_language_names', {})
        if adapter == 'plamo3-pfml3':
            codes = self.protocol['official_language_codes']
            prompt = text
            options.update(source_lang=codes[source], target_lang=codes[target])
        elif adapter == 'translategemma-structured':
            content = dict(type='text', source_lang_code=names[source], target_lang_code=names[target], text=text)
            return json.dumps(content, ensure_ascii=False), tokenizer.apply_chat_template(
                [{'role': 'user', 'content': [content]}], tokenize=True, add_generation_prompt=True, return_dict=False)
        elif adapter == 'milmmt-raw':
            src, tgt = names[source], names[target]
            prompt = f'Translate this from {src} to {tgt}:\n{src}: {text}\n{tgt}:'
            return prompt, tokenizer.encode(prompt, add_special_tokens=False)
        elif adapter == 'index-chat':
            prompt = ('\u8bf7\u5c06\u4ee5\u4e0b\u6587\u672c\u7ffb\u8bd1\u4e3a' + names[target]
                      + '\uff0c\u76f4\u63a5\u8f93\u51fa\u7ffb\u8bd1\u7ed3\u679c\uff0c'
                        '\u4e0d\u8981\u8fdb\u884c\u4efb\u4f55\u89e3\u91ca\u3002\n\n' + text.strip())
            options['enable_thinking'] = False
        elif adapter == 'tower-chat':
            src, tgt = names[source], names[target]
            prompt = f'Translate the following {src} source text to {tgt}:\n{src}: {text}\n{tgt}: '
        elif adapter in ('gemma3-official-chat-0shot', 'qwen35-chat-nothink'):
            prompt = f'Translate the following text from {names[source]} to {names[target]}.\nOutput only the translation.\n\n{text}'
            if adapter == 'qwen35-chat-nothink':
                options['enable_thinking'] = False
        elif adapter == 'hy-mt2-chat':
            template = self.protocol['prompt']
            prompt = template['template'].format(target_lang=template['target_names'][target], source_text=text)
        elif adapter == 'hy-mt3-chat':
            prompt = (f'Translate the following text into {names[target]}'
                      '. Note that you should only output the translated result without any additional explanation:\n\n'
                      f'{text}')
        else:
            raise ValueError(f'Unknown Transformers adapter: {adapter}')
        rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False,
                                                 add_generation_prompt=True, **options)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if adapter == 'plamo3-pfml3':
            if not ids or ids[0] != 1 or ids.count(1) != 1:
                raise ValueError('Expected one leading BOS token in the PLaMo prompt')
            return rendered, ids
        return prompt, ids

    def generate(self, rows, benchmark, direction):
        from transformers import LogitsProcessorList

        tokenizer = self.tokenizer
        settings = self.settings
        encoded = [self.encode(row) for row in rows]
        config = deepcopy(self.config)
        if self.seq2seq:
            target = tokenizer.convert_tokens_to_ids(rows[0]['target_language'])
            if target is None or target == tokenizer.unk_token_id:
                raise ValueError(f'Unknown NLLB target language in {direction}')
            config.forced_bos_token_id = target
        context = settings.get('context_limit', getattr(self.model.config, 'max_position_embeddings', 8192))
        max_new_tokens = settings['max_new_tokens']
        source_limit = context - max_new_tokens if self.segment_seed else settings.get('input_context_limit', context)
        eos_ids = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
        batch_size = self.batch_sizes[benchmark]
        order = list(range(len(rows)))
        if not self.segment_seed and self.adapter != 'hy-mt2-chat':
            order.sort(key=lambda index: len(encoded[index][1]))
        results = [None] * len(rows)
        with self.torch.inference_mode():
            for offset in range(0, len(rows), batch_size):
                indices = order[offset:offset + batch_size]
                inputs = tokenizer.pad({'input_ids': [encoded[index][1] for index in indices]},
                                       padding=True, return_tensors='pt', return_attention_mask=True).to(self.device)
                width = inputs.input_ids.shape[1]
                budget = max_new_tokens
                if not (self.seq2seq or self.segment_seed):
                    budget = min(budget, context - width)
                if width > source_limit or budget < 1:
                    raise ValueError(f'Input length {width} exceeds the {direction} context budget')
                config.max_new_tokens = budget
                options = {}
                if settings.get('presence_penalty'):
                    options['logits_processor'] = LogitsProcessorList([PresencePenalty(width, settings['presence_penalty'])])
                seed = None
                if config.do_sample:
                    position = rows[indices[0]]['sentence_id'] if self.segment_seed else offset
                    material = f'{settings["seed"]}:{direction}:{position}'.encode()
                    seed = int.from_bytes(hashlib.sha256(material).digest()[:4], 'big')
                    self.torch.manual_seed(seed)
                start = 1 if self.seq2seq else width
                output = self.model.generate(**inputs, generation_config=config, **options)[:, start:].tolist()
                for index, tokens in zip(indices, output, strict=True):
                    end = next((i + 1 for i, token in enumerate(tokens) if token in eos_ids), None)
                    text = tokenizer.decode(tokens[:end], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False if self.segment_seed else None)
                    if self.adapter == 'index-chat':
                        text = text.split('</think>', 1)[-1].strip().removeprefix('<think>')
                    prompt, ids = encoded[index]
                    results[index] = dict(rows[index], hypothesis=text.strip(), prompt=prompt, prompt_tokens=len(ids),
                                          generated_tokens=end or len(tokens), hit_max_new_tokens=end is None, seed=seed)
        return results
