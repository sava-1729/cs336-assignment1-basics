import os
from typing import BinaryIO, List, Set, Dict, Tuple
import regex as re
from multiprocessing import Pool
from tqdm import tqdm

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pretokenize(text: str, special_tokens: Set[str], pretokenize_pattern: str) -> Dict[Tuple[bytes, ...], int]:
    hard_splits = re.split("("+("|".join([re.escape(spltok) for spltok in special_tokens]))+")", text) # safe split by special tokens
    pretoken_counts = {}
    for part in hard_splits:
        if str(part) not in special_tokens:
            for pretoken_r in re.finditer(pretokenize_pattern, str(part)):
                pretoken = pretoken_r.group()
                if pretoken != "":
                    byte_tuple = tuple(bytes([x]) for x in pretoken.encode('utf8')) # need to separate bytes so that merging can be done later
                    if byte_tuple not in pretoken_counts:
                        pretoken_counts[byte_tuple] = 0
                    pretoken_counts[byte_tuple] += 1
    # print(pretoken_counts)
    return pretoken_counts

def bpe_tokenize(input_path, vocab_size, special_tokens, **kwargs) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    VOCABULARY_BYTE2ID = {bytes([i]) : i for i in range(256)}
    VOCABULARY_ID2BYTE = {i : bytes([i]) for i in range(256)}
    BPE_MERGES = []
    current_size = 256
    for spl in special_tokens:
        VOCABULARY_BYTE2ID[spl.encode('utf8')] = current_size
        VOCABULARY_ID2BYTE[current_size] = spl.encode('utf8')
        current_size += 1

    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        total_pretoken_counts = {}
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
            # print("Null characters in chunk:", chunk.count(chr(0)))
            # Run pre-tokenization on your chunk and store the counts for each pre-token
            chunk_pretoken_counts = pretokenize(chunk, special_tokens, PAT)
            for pretoken_b, count in chunk_pretoken_counts.items():
                if pretoken_b not in total_pretoken_counts:
                    total_pretoken_counts[pretoken_b] = 0
                total_pretoken_counts[pretoken_b] += count

        # Compute byte-pair counts, and find highest occurring
        bytepair_counts = {} # ID-pair -> # of occurrences
        mostfreq_bytepair = None
        count = 0
        for pretoken_b in total_pretoken_counts:
            for i in range(len(pretoken_b) - 1):
                bytepair_i = (pretoken_b[i], pretoken_b[i+1]) # pretoken_b has type Tuple[bytes, ...]
                if bytepair_i not in bytepair_counts:
                    bytepair_counts[bytepair_i] = 0
                bytepair_counts[bytepair_i] += total_pretoken_counts[pretoken_b]
                if count < bytepair_counts[bytepair_i]:
                    count = bytepair_counts[bytepair_i]
                    mostfreq_bytepair = bytepair_i # tuple[bytes, bytes]
                elif count == bytepair_counts[bytepair_i] and mostfreq_bytepair < bytepair_i:
                    count = bytepair_counts[bytepair_i]
                    mostfreq_bytepair = bytepair_i # tuple[bytes, bytes]
        # print(bytepair_counts)
        # Train the BPE tokenizer
        while current_size < vocab_size:
            if mostfreq_bytepair is None:
                break

            # Add to vocabulary
            VOCABULARY_BYTE2ID[b"".join(mostfreq_bytepair)] = current_size
            VOCABULARY_ID2BYTE[current_size] = b"".join(mostfreq_bytepair)
            BPE_MERGES.append(mostfreq_bytepair)
            current_size += 1

            # Perform merging
            new_pretoken_counts = {}
            bytepair_counts = {} # ID-pair -> # of occurrences
            new_mostfreq_bytepair = None
            count = 0
            for pretoken_b in total_pretoken_counts:
                # Update pretokens
                newpretoken_b = tuple()
                i = 0
                while i < len(pretoken_b):
                    if i < len(pretoken_b) - 1 and mostfreq_bytepair == (pretoken_b[i], pretoken_b[i+1]):
                        newpretoken_b += (pretoken_b[i] + pretoken_b[i+1],)
                        i += 2
                    else:
                        newpretoken_b += (pretoken_b[i],)
                        i += 1
                new_pretoken_counts[newpretoken_b] = total_pretoken_counts[pretoken_b]

                # Update byte-pair counts
                for i in range(len(newpretoken_b) - 1):
                    bytepair_i = (newpretoken_b[i], newpretoken_b[i+1]) # newpretoken_b has type Tuple[bytes, ...]
                    if bytepair_i not in bytepair_counts:
                        bytepair_counts[bytepair_i] = 0
                    bytepair_counts[bytepair_i] += new_pretoken_counts[newpretoken_b]
                    if count < bytepair_counts[bytepair_i]:
                        count = bytepair_counts[bytepair_i]
                        new_mostfreq_bytepair = bytepair_i
                    elif count == bytepair_counts[bytepair_i] and new_mostfreq_bytepair < bytepair_i:
                        count = bytepair_counts[bytepair_i]
                        new_mostfreq_bytepair = bytepair_i # tuple[bytes, bytes]

            total_pretoken_counts = new_pretoken_counts
            mostfreq_bytepair = new_mostfreq_bytepair
    return VOCABULARY_ID2BYTE, BPE_MERGES

def pretokenize_fast(input_text: str, special_tokens: Set[str], pretokenize_pattern: str):
    hard_splits = [input_text]
    if len(special_tokens) > 0:
        hard_splits = re.split("("+("|".join([re.escape(spltok) for spltok in special_tokens]))+")", input_text) # safe split by special tokens
    pretoken_counts = {}
    for part in tqdm(hard_splits):
        if str(part) not in special_tokens:
            for pretoken_r in re.finditer(pretokenize_pattern, str(part)):
                pretoken = pretoken_r.group()
                if pretoken != "":
                    byte_tuple = tuple(x for x in pretoken.encode('utf8')) # storing each byte of pretoken as its vocab ID
                    if byte_tuple not in pretoken_counts:
                        pretoken_counts[byte_tuple] = 0
                    pretoken_counts[byte_tuple] += 1
    # print(pretoken_counts)
    return pretoken_counts

def pretokenize_from_file(input_path: str, start_byte: int, end_byte: int, special_tokens: Set[str], pretokenize_pattern: str) -> Dict[Tuple[int, ...], int]:
    with open(input_path, "rb") as f:
        f.seek(start_byte)
        text = f.read(end_byte - start_byte).decode("utf-8", errors="ignore")
        return pretokenize_fast(text, special_tokens, pretokenize_pattern)

def bpe_tokenize_fast(input_path, vocab_size, special_tokens, **kwargs) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    VOCABULARY_BYTE2ID = {bytes([i]) : i for i in range(256)}
    VOCABULARY_ID2BYTE = {i : bytes([i]) for i in range(256)}
    BPE_MERGES = []
    current_size = 256
    for spl in special_tokens:
        VOCABULARY_BYTE2ID[spl.encode('utf8')] = current_size
        VOCABULARY_ID2BYTE[current_size] = spl.encode('utf8')
        current_size += 1

    with open(input_path, "rb") as f:
        start_time = time.time()
        num_processes = kwargs.get("num_pretokenization_processes", 10)
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        print("Found chunk boundaries")

        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        total_pretoken_counts = {}
        pretokens = set()
        pretokenize_args = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            pretokenize_args.append((input_path, start, end, special_tokens.copy(), PAT))
        with Pool(processes=num_processes) as pool:
            results = pool.starmap(pretokenize_from_file, pretokenize_args)
        end_time = time.time()
        # Run pre-tokenization on your chunk and store the counts for each pre-token
        for result in results:
            for pretoken_b, count in result.items():
                if pretoken_b not in total_pretoken_counts:
                    total_pretoken_counts[pretoken_b] = 0
                total_pretoken_counts[pretoken_b] += count
                pretokens.add(pretoken_b)
        pretokens = list(pretokens)
        print(f"Pretokenization complete in {end_time-start_time} s. {len(pretokens)} pretokens generated.")
        if all(len(pretoken) == 1 for pretoken in pretokens):
            return VOCABULARY_ID2BYTE, BPE_MERGES

        # Compute byte-pair counts, and find highest occurring
        bytepair_counts: Dict[Tuple[int, int], int] = {} # bytes-pair -> # of occurrences
        bytepair_pos: Dict[Tuple[int, int], Dict[int, int]] = {}
        for pretoken_idx, pretoken_b in enumerate(pretokens):
            for i in range(len(pretoken_b) - 1):
                bytepair_i = (pretoken_b[i], pretoken_b[i+1]) # pretoken_b has type Tuple[int, ...]
                if bytepair_i not in bytepair_counts:
                    bytepair_counts[bytepair_i] = 0
                if bytepair_i not in bytepair_pos:
                    bytepair_pos[bytepair_i] = {}
                if pretoken_idx not in bytepair_pos[bytepair_i]:
                    bytepair_pos[bytepair_i][pretoken_idx] = 0
                bytepair_counts[bytepair_i] += total_pretoken_counts[pretoken_b]
                bytepair_pos[bytepair_i][pretoken_idx] += 1
        _, next_merge = max([(bytepair_counts[pair], tuple(VOCABULARY_ID2BYTE[x] for x in pair)) for pair in bytepair_counts])
        mostfreq_bytepair = tuple(VOCABULARY_BYTE2ID[x] for x in next_merge)

        # print(bytepair_counts)
        # Train the BPE tokenizer
        while current_size < vocab_size:
            if current_size % 500 == 0:
                print("Current vocab size:", current_size)
            if mostfreq_bytepair is None:
                break
            # print(mostfreq_bytepair)
            # Add to vocabulary
            merged_symbol = b"".join(VOCABULARY_ID2BYTE[x] for x in mostfreq_bytepair)
            merged_id = current_size
            VOCABULARY_BYTE2ID[merged_symbol] = merged_id
            VOCABULARY_ID2BYTE[merged_id] = merged_symbol
            BPE_MERGES.append(tuple(VOCABULARY_ID2BYTE[x] for x in mostfreq_bytepair))
            current_size += 1

            # Update counts
            for pretoken_index, count_in_pretoken in bytepair_pos[mostfreq_bytepair].items():
                if count_in_pretoken == 0:
                    continue
                pretoken = pretokens[pretoken_index]
                count = total_pretoken_counts[pretoken]
                i = 0
                while i < len(pretoken) - 1:
                    if pretoken[i:i+2] == mostfreq_bytepair:
                        if i != 0:
                            old_prefix_pair = (pretoken[i-1], pretoken[i])
                            new_prefix_pair = (pretoken[i-1], merged_id)
                            if new_prefix_pair not in bytepair_counts:
                                bytepair_counts[new_prefix_pair] = 0
                            if new_prefix_pair not in bytepair_pos:
                                bytepair_pos[new_prefix_pair] = {}
                            if pretoken_index not in bytepair_pos[new_prefix_pair]:
                                bytepair_pos[new_prefix_pair][pretoken_index] = 0
                            bytepair_counts[new_prefix_pair] += count
                            bytepair_counts[old_prefix_pair] -= count
                            bytepair_pos[new_prefix_pair][pretoken_index] += 1
                            bytepair_pos[old_prefix_pair][pretoken_index] -= 1
                        if i+1 < len(pretoken) - 1:
                            old_suffix_pair = (pretoken[i+1], pretoken[i+2])
                            new_suffix_pair = (merged_id, pretoken[i+2])
                            if new_suffix_pair not in bytepair_counts:
                                bytepair_counts[new_suffix_pair] = 0
                            if new_suffix_pair not in bytepair_pos:
                                bytepair_pos[new_suffix_pair] = {}
                            if pretoken_index not in bytepair_pos[new_suffix_pair]:
                                bytepair_pos[new_suffix_pair][pretoken_index] = 0
                            bytepair_counts[new_suffix_pair] += count
                            bytepair_counts[old_suffix_pair] -= count
                            bytepair_pos[new_suffix_pair][pretoken_index] += 1
                            bytepair_pos[old_suffix_pair][pretoken_index] -= 1
                        pretoken = pretoken[:i] + (merged_id, ) + pretoken[i+2:]
                    i += 1
                total_pretoken_counts[pretoken] = total_pretoken_counts[pretokens[pretoken_index]]
                total_pretoken_counts[pretokens[pretoken_index]] = 0
                pretokens[pretoken_index] = pretoken
            bytepair_counts[mostfreq_bytepair] = 0
            del bytepair_pos[mostfreq_bytepair]
            # print(pretokens)
            if all(len(pretoken) == 1 for pretoken in pretokens):
                break
            count, next_merge = max([(bytepair_counts[pair], tuple(VOCABULARY_ID2BYTE[x] for x in pair)) for pair in bytepair_counts])
            mostfreq_bytepair = tuple(VOCABULARY_BYTE2ID[x] for x in next_merge)

    return VOCABULARY_ID2BYTE, BPE_MERGES


if __name__ == "__main__":
    import json
    import time
    import argparse
    from pathlib import Path
    argparser = argparse.ArgumentParser()
    argparser.add_argument("input_path", type=Path)
    argparser.add_argument("max_vocab_size", type=int)
    argparser.add_argument("num_processes", type=int, choices=list(range(21)))
    args = argparser.parse_args()

    start_time = time.time()
    vocab, merges = bpe_tokenize_fast(
        input_path=str(args.input_path),
        vocab_size=args.max_vocab_size,
        special_tokens=["<|endoftext|>"],
        num_tokenization_processes=args.num_processes
    )
    end_time = time.time()
    print("Time elapsed:", end_time - start_time)
    outdir: Path = args.input_path.parent.parent / "out"
    outdir.mkdir(parents=True, exist_ok=True)
    vocab_outpath = outdir / (args.input_path.stem + "_vocab.json")
    merges_outpath = outdir / (args.input_path.stem + "_merges.txt")
    largesttokens_outpath = outdir / (args.input_path.stem + "_largesttokens.txt")

    with open(vocab_outpath, "w+", encoding="utf-8") as f:
        vocab_hex = {token_id: token.hex() for token_id, token in vocab.items()}
        json.dump(vocab_hex, f, indent=4, ensure_ascii=False)
    with open(merges_outpath, "w+", encoding="utf-8") as f:
        for token1, token2 in merges:
            f.write(f"{token1.hex()} {token2.hex()}\n")
    with open(largesttokens_outpath, "w+", encoding="utf-8") as f:
        max_token_length = max(len(token) for token in vocab.values())
        longest_tokens = [token for token in vocab.values() if len(token) == max_token_length]
        f.write(f"Max token length: {max_token_length}\n")
        f.write(str(longest_tokens))