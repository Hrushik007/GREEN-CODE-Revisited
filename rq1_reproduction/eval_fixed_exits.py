#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import gc, json, os, sys, time
import datasets, torch
from transformers import AutoTokenizer

sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
from src.eval.evaluator import Evaluator
from src.models.opt.modeling_opt_single_head_fixed_exit import OPTEESingleHead

MODEL_ID = f'{GC_ROOT}/models/opt-java'
TOKENIZER_ID = 'facebook/opt-2.7b'
EXIT_INDICES = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 31]
OUTPUT_DIR = f'{GC_ROOT}/rq1_reproduction/results/replication/opt_java'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("Fixed-exit evaluation — OPT-2.7B x JavaCorpus")
print(f"Exit layers: {EXIT_INDICES}")
print("=" * 60)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, use_fast=False)
dataset = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', 'java', trust_remote_code=True)['test']
print(f"Dataset: {len(dataset)} test samples")

def patch_decoder_exit(model, exit_index):
    decoder = model.model.decoder
    original_forward = decoder.forward
    
    def patched_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        return result
    
    
    decoder._fixed_exit_layer = exit_index

    import types
    from typing import List, Optional, Tuple, Union
    from transformers.modeling_outputs import BaseModelOutputWithPast
    from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask
    from src.models.opt.modeling_opt_single_head_fixed_exit import BaseModelOutputWithPastAndExitLayer
    import torch.nn as nn
    
    def new_forward(
        self,
        input_ids=None,
        attention_mask=None,
        head_mask=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        threshhold=None,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            input_shape = input_ids.size()
            input_ids = input_ids.view(-1, input_shape[-1])
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.size()[:-1]
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        batch_size, seq_length = input_shape
        past_key_values_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        mask_seq_length = past_key_values_length + seq_length

        if self._use_flash_attention_2:
            causal_attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
            attention_mask = (
                torch.ones(batch_size, mask_seq_length, device=inputs_embeds.device)
                if attention_mask is None
                else attention_mask
            )
        else:
            if attention_mask is None:
                attention_mask = torch.ones(batch_size, mask_seq_length, device=inputs_embeds.device)
            elif attention_mask.shape[1] != mask_seq_length:
                raise ValueError(
                    f"The provided attention mask has length {attention_mask.shape[1]}, but its length should be "
                    f"{mask_seq_length} (sum of the lengths of current and past inputs)"
                )
            causal_attention_mask = _prepare_4d_causal_attention_mask(
                attention_mask, input_shape, inputs_embeds, past_key_values_length
            )

        pos_embeds = self.embed_positions(attention_mask, past_key_values_length)

        if self.project_in is not None:
            inputs_embeds = self.project_in(inputs_embeds)

        hidden_states = inputs_embeds + pos_embeds

        if self.gradient_checkpointing and self.training:
            if use_cache:
                use_cache = False

        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        next_decoder_cache = () if use_cache else None

        exit_layer = self._fixed_exit_layer

        for attn_mask, mask_name in zip([head_mask], ["head_mask"]):
            if attn_mask is not None:
                if attn_mask.size()[0] != (len(self.layers)):
                    raise ValueError(
                        f"The `{mask_name}` should be specified for {len(self.layers)} layers, but it is for"
                        f" {head_mask.size()[0]}."
                    )

        for idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            if self.training:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:
                    continue

            past_key_value = past_key_values[idx] if past_key_values is not None else None

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states, causal_attention_mask,
                    head_mask[idx] if head_mask is not None else None,
                    None, output_attentions, use_cache,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states, attention_mask=causal_attention_mask,
                    layer_head_mask=(head_mask[idx] if head_mask is not None else None),
                    past_key_value=past_key_value,
                    output_attentions=output_attentions, use_cache=use_cache,
                )
            hidden_states = layer_outputs[0]

            if use_cache:
                next_decoder_cache += (layer_outputs[2 if output_attentions else 1],)

            if output_attentions:
                all_self_attns += (layer_outputs[1],)

            if not self.training and idx == exit_layer and self.mode == "infer_ee":
                for i in range(idx + 1, len(self.layers)):
                    if output_hidden_states:
                        all_hidden_states += (hidden_states,)
                break

        if self.final_layer_norm is not None:
            hidden_states = self.final_layer_norm(hidden_states)
            if self.mode == "finetune":
                all_hidden_states = list(all_hidden_states)
                for idx_pos in self.exit_positions:
                    all_hidden_states[idx_pos + 1] = self.final_layer_norm(all_hidden_states[idx_pos + 1])

        if self.project_out is not None:
            hidden_states = self.project_out(hidden_states)
            if self.mode == "finetune":
                all_hidden_states = list(all_hidden_states)
                for idx_pos in self.exit_positions:
                    all_hidden_states[idx_pos] = self.project_out(all_hidden_states[idx_pos])

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        next_cache = next_decoder_cache if use_cache else None
        if not return_dict:
            return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
        return BaseModelOutputWithPastAndExitLayer(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            exit_layer=exit_layer
        )
    
    decoder.forward = types.MethodType(new_forward, decoder)
    return model


all_results = []
for exit_idx in EXIT_INDICES:
    print(f"\n--- Evaluating exit_index = {exit_idx} ---")
    t0 = time.time()

    model = OPTEESingleHead.from_pretrained(MODEL_ID, mode="infer_ee")
    model = model.to("cuda")
    model.eval()

    if exit_idx < 31:
        patch_decoder_exit(model, exit_idx)
    else:
        model.model.decoder._fixed_exit_layer = None
        import types

    evaluator = Evaluator(model, tokenizer, dataset, max_ctx_size=1024, device="cuda")

    with torch.no_grad():
        codebleu, chrf, rouge, bleu, rest = evaluator.evaluate(
            max_new=15, num_samples=1000, context_fraction=0.2, language="java"
        )

    elapsed = time.time() - t0
    result = {
        'exit_index': exit_idx,
        'codebleu': codebleu, 'chrf': chrf, 'rouge': rouge, 'bleu': bleu,
        'rest': rest, 'eval_time_s': elapsed
    }
    all_results.append(result)

    print(f"  CodeBLEU={codebleu['codebleu']:.4f}  RougeL={rouge['rougeL']:.4f}  BLEU={bleu['bleu']:.4f}  Energy={rest['mean_energy']:.1f}mJ  Time={rest['mean_time']:.3f}s  [{elapsed:.0f}s]")

    with open(os.path.join(OUTPUT_DIR, f'eval_exit_{exit_idx}.json'), 'w') as f:
        json.dump(result, f, indent=2)

    model.cpu()
    del model, evaluator
    gc.collect()
    torch.cuda.empty_cache()

with open(os.path.join(OUTPUT_DIR, 'eval_all_fixed_exits.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n{'Exit':>5} | {'CodeBLEU':>10} | {'RougeL':>10} | {'BLEU':>10} | {'CHRF':>10} | {'Energy(mJ)':>12} | {'Time(s)':>10}")
print("-" * 85)
for r in all_results:
    print(f"{r['exit_index']:>5} | {r['codebleu']['codebleu']:>10.4f} | {r['rouge']['rougeL']:>10.4f} | {r['bleu']['bleu']:>10.4f} | {r['chrf']['score']:>10.2f} | {r['rest']['mean_energy']:>12.2f} | {r['rest']['mean_time']:>10.4f}")

print("\nDone! Results saved to:", OUTPUT_DIR)
