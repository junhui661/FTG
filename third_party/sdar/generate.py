import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache


def top_k_logits(logits, k):
    if k <= 0:
        return logits
    else:
        values, _ = torch.topk(logits, k)
        min_values = values[..., -1, None]
        return torch.where(logits < min_values, torch.full_like(logits, float("-inf")), logits)


def top_p_logits(logits, p):
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_mask = cumulative_probs > p
    sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
    sorted_mask[..., 0] = False
    mask_indices = torch.scatter(
        torch.full_like(logits, False, dtype=torch.bool), -1, sorted_indices, sorted_mask
    )
    logits = logits.masked_fill(mask_indices, float("-inf"))
    return logits


def detect_tail_copy_repetition(tokens, min_repeats=10):
    n = len(tokens)
    if n < 2:
        return False

    for L in range(1, n // 2 + 1):
        unit = tokens[-L:]
        repeats = 1

        idx = n - L
        while idx - L >= 0 and tokens[idx - L : idx] == unit:
            repeats += 1
            idx -= L

        if repeats >= min_repeats:
            return True

    return False


def sample_with_temperature_topk_topp(logits, temperature=1.0, top_k=0, top_p=1.0):
    orig_shape = logits.shape[:-1]
    vocab_size = logits.shape[-1]

    logits = logits.reshape(-1, vocab_size)

    logits = logits / temperature if temperature != 1.0 else logits
    ori_probs = F.softmax(logits, dim=-1)

    if top_k > 0:
        logits = top_k_logits(logits, top_k)
    if top_p < 1.0:
        logits = top_p_logits(logits, top_p)

    probs = F.softmax(logits, dim=-1)
    assert probs.dim() == 2

    token = torch.multinomial(probs, num_samples=1)

    token_prob = torch.gather(ori_probs, -1, token)

    return token.view(*orig_shape), token_prob.view(*orig_shape)


def get_num_transfer_tokens(block_length, steps):
    base = block_length // steps
    remainder = block_length % steps
    num_transfer_tokens = torch.zeros(steps, dtype=torch.int64) + base
    num_transfer_tokens[:remainder] += 1
    return num_transfer_tokens


@torch.no_grad()
def block_diffusion_generate(
    model,
    inputs,
    mask_id,
    max_sequence_length=32768,
    gen_length=128,
    block_length=8,
    denoising_steps=8,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    remasking_strategy="low_confidence_dynamic",
    confidence_threshold=0.9,
    stopping_criteria_idx=None,
    table_gate=None,
    fact_gate=None,
):

    model.eval()
    input_ids = inputs["input_ids"]
    prompt_length = input_ids.shape[1]
    past_key_values = DynamicCache()
    gen_length = min(gen_length, max_sequence_length - prompt_length)
    if gen_length <= 0:
        return input_ids

    num_blocks = (prompt_length + gen_length + block_length - 1) // block_length
    total_length = num_blocks * block_length

    block_mask = torch.tril(torch.ones(num_blocks, num_blocks, device=model.device))
    block_diffusion_attention_mask = (
        block_mask.repeat_interleave(block_length, dim=0)
        .repeat_interleave(block_length, dim=1)
        .unsqueeze(0)
    )
    position_ids = torch.arange(total_length, device=model.device).unsqueeze(0)

    x = torch.full((1, total_length), mask_id, dtype=torch.long, device=model.device)
    x[:, :prompt_length] = input_ids
    prefill_blocks = prompt_length // block_length
    prefill_length = prefill_blocks * block_length

    if prefill_length > 0:
        cur_x = x[:, :prefill_length]
        cur_attn_mask = block_diffusion_attention_mask[:, :prefill_length, :prefill_length]
        cur_position_ids = position_ids[:, :prefill_length]
        model(
            input_ids=cur_x,
            pixel_values=inputs.get("pixel_values", None),
            image_sizes=inputs.get("image_sizes", None),
            pixel_values_videos=inputs.get("pixel_values_videos", None),
            image_sizes_videos=inputs.get("image_sizes_videos", None),
            attention_mask=cur_attn_mask,
            position_ids=cur_position_ids,
            past_key_values=past_key_values,
            use_cache=True,
            store_kv=True,
        )

    num_transfer_tokens = get_num_transfer_tokens(block_length, denoising_steps)

    for num_block in range(prefill_blocks, num_blocks):
        cur_x = x[:, num_block * block_length : (num_block + 1) * block_length].clone()
        cur_attn_mask = block_diffusion_attention_mask[
            :,
            num_block * block_length : (num_block + 1) * block_length,
            : (num_block + 1) * block_length,
        ]
        cur_position_ids = position_ids[
            :, num_block * block_length : (num_block + 1) * block_length
        ]
        for step in range(denoising_steps + 1):
            mask_index = cur_x == mask_id
            if mask_index.sum() == 0:

                model(
                    cur_x,
                    attention_mask=cur_attn_mask,
                    position_ids=cur_position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    store_kv=True,
                )
                break

            logits = model(
                cur_x,
                attention_mask=cur_attn_mask,
                position_ids=cur_position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                store_kv=False,
            ).logits

            x0, x0_p = sample_with_temperature_topk_topp(
                logits, temperature=temperature, top_k=top_k, top_p=top_p
            )

            if fact_gate is not None:
                x0, x0_p = fact_gate.adjust(cur_x, x0, x0_p, logits, num_block, step)
            if remasking_strategy == "sequential":
                transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                for j in range(cur_x.shape[0]):
                    if mask_index[j].any():
                        first_mask_index = mask_index[j].nonzero(as_tuple=True)[0].min().item()
                        transfer_index[
                            j, first_mask_index : first_mask_index + num_transfer_tokens[step]
                        ] = True
                    else:
                        raise ValueError("No mask tokens found in the current block.")

            elif remasking_strategy == "low_confidence_static":
                confidence = torch.where(mask_index, x0_p, -torch.inf)
                transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                for j in range(confidence.shape[0]):
                    _, idx = torch.topk(confidence[j], num_transfer_tokens[step])
                    transfer_index[j, idx] = True

            elif remasking_strategy == "low_confidence_dynamic":
                confidence = torch.where(mask_index, x0_p, -torch.inf)
                transfer_index = torch.zeros_like(x0, dtype=torch.bool)
                for j in range(confidence.shape[0]):
                    high_conf_mask = confidence[j] > confidence_threshold
                    num_high_confidence = high_conf_mask.sum()
                    if num_high_confidence >= num_transfer_tokens[step]:
                        transfer_index[j] = high_conf_mask
                    else:
                        _, idx = torch.topk(confidence[j], num_transfer_tokens[step])
                        transfer_index[j, idx] = True
            else:
                raise ValueError(f"Unknown remasking strategy: {remasking_strategy}")

            if fact_gate is not None:
                transfer_index = fact_gate.commit(cur_x, x0, x0_p, transfer_index, num_block, step)
            if table_gate is not None:
                transfer_index = table_gate(
                    model,
                    cur_x,
                    x0,
                    x0_p,
                    transfer_index,
                    num_block,
                    step,
                    prompt_length,
                    cur_attn_mask,
                    cur_position_ids,
                    past_key_values,
                    logits,
                )
            cur_x[transfer_index] = x0[transfer_index]

        x[:, num_block * block_length : (num_block + 1) * block_length] = cur_x
        generated_tokens = x[0, prompt_length : num_block * block_length + block_length].tolist()
        if detect_tail_copy_repetition(generated_tokens, min_repeats=20):
            print("Detected self-replicating repetition at the end, halting generation early!")
            break
        if stopping_criteria_idx is not None and any(
            stop_idx in x[:, prompt_length:] for stop_idx in stopping_criteria_idx
        ):
            break

    return x
