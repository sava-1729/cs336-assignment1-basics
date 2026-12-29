from typing import Iterable, Iterator
import json
import regex as re

class BPETokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab
        self.special_tokens = special_tokens if special_tokens else []
        self.special_tokens.sort(reverse=True)
        self.special_tokens_set = set(self.special_tokens)
        max_token_id = max(vocab)
        for spl_token in self.special_tokens_set:
            spl_token_bytes = spl_token.encode('utf8')
            if spl_token_bytes not in self.vocab.values():
                max_token_id += 1
                self.vocab[max_token_id] = spl_token_bytes
        self.vocab_bytes2id: dict[bytes, int] = {}
        for token_id, token in self.vocab.items():
            self.vocab_bytes2id[token] = token_id
        self.merge_order = {(self.vocab_bytes2id[merge[0]], self.vocab_bytes2id[merge[1]]): i for i, merge in enumerate(merges)}
        # self.merges = merges # used only by the deprecated self.__encode_pretoken__

    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        with open(vocab_filepath, "r") as v:
            vocab = json.load(v)
        for token_id, token in vocab.items():
            vocab[token_id] = bytes.fromhex(token)
        merges = []
        with open(merges_filepath, "r") as m:
            token1, token2 = m.readline().strip("\n").split()
            merges.append((bytes.fromhex(token1), bytes.fromhex(token2)))
        return BPETokenizer(vocab, merges, special_tokens)

    def __encode_pretoken_fast__(self, pretoken: str) -> tuple[int]:
        encoded_pretoken = tuple(self.vocab_bytes2id[bytes([b])] for b in pretoken.encode('utf8'))
        local_merges = {}
        while True:
            local_merges = {}
            for i in range(len(encoded_pretoken)-1):
                if encoded_pretoken[i : i + 2] in self.merge_order:
                    local_merges[self.merge_order[encoded_pretoken[i : i + 2]]] = encoded_pretoken[i : i + 2]
            if len(local_merges) == 0:
                break
            token1, token2 = local_merges[min(local_merges)]
            i = 0
            while i < len(encoded_pretoken) - 1:
                if encoded_pretoken[i : i + 2] == tuple((token1, token2)):
                    # Apply the merge
                    mergedtoken_id = self.vocab_bytes2id[self.vocab[token1]+self.vocab[token2]]
                    encoded_pretoken = encoded_pretoken[:i] + (mergedtoken_id,) + encoded_pretoken[i+2:]
                i += 1
        return encoded_pretoken

    def __encode_pretoken__(self, pretoken: str) -> tuple[int]:
        raise NotImplementedError
        encoded_pretoken = tuple(self.vocab_bytes2id[bytes([b])] for b in pretoken.encode('utf8'))
        for token1, token2 in self.merges:
            i = 0
            while i < len(encoded_pretoken) - 1:
                if encoded_pretoken[i : i + 2] == tuple((self.vocab_bytes2id[token1], self.vocab_bytes2id[token2])):
                    # Apply the merge
                    encoded_pretoken = encoded_pretoken[:i] + (self.vocab_bytes2id[token1+token2],) + encoded_pretoken[i+2:]
                i += 1
        return encoded_pretoken

    def __split_by_special__(self, text: str) -> list[str]:
        hard_splits = [text]
        if len(self.special_tokens) > 0:
            hard_splits = re.split("("+("|".join([re.escape(spltok) for spltok in self.special_tokens]))+")", text) # safe split by special tokens
        return [str(split) for split in hard_splits]

    def __iterate_pretokens__(self, safe_text: str) -> Iterable[str]:
        # safe_text should not contain any special tokens
        for match in re.finditer(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""", safe_text):
            yield match.group()
    
    def encode(self, text: str) -> list[int]:
        hard_splits = self.__split_by_special__(text)
        encoded_text = []
        for part in hard_splits:
            if part in self.special_tokens_set:
                encoded_text.append(self.vocab_bytes2id[part.encode('utf8')])
            else:
                for pretoken in self.__iterate_pretokens__(part):
                    encoded_text.extend(self.__encode_pretoken_fast__(pretoken))
        return encoded_text

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            hard_splits = self.__split_by_special__(text)
            for part in hard_splits:
                if part in self.special_tokens_set:
                    yield self.vocab_bytes2id[part.encode('utf8')]
                else:
                    for pretoken in self.__iterate_pretokens__(part):
                        for token_id in self.__encode_pretoken_fast__(pretoken):
                            yield token_id
    
    def decode(self, ids: list[int]) -> str:
        tokenbytes = b""
        for tokenid in ids:
            tokenbytes += self.vocab[tokenid]
        return tokenbytes.decode("utf-8", errors="replace")
