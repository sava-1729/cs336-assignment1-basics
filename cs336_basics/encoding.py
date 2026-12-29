from typing import List
from time import perf_counter_ns
import numpy as np

def encode_utf8(char: str) -> List[bytearray]:
    code_point = ord(char)
    assert code_point >= 0
    num_bits = code_point.bit_length()
    char_encoded = []
    if num_bits <= 7:
        char_encoded = [code_point]
    elif num_bits <= 11:
        first_byte_leading_bits = 6 # 110 in decimal
        first_byte = (first_byte_leading_bits << 5) + (code_point >> 6)
        remaining_bytes_leading_bits = 2 # 10 in decimal
        second_byte = (remaining_bytes_leading_bits << 6) + (code_point & ((1 << 6) - 1))
        char_encoded = [first_byte, second_byte]
    elif num_bits <= 16:
        first_byte_leading_bits = 14 # 1110 in decimal
        first_byte = (first_byte_leading_bits << 4) + (code_point >> 12)
        remaining_bytes_leading_bits = 2 # 10 in decimal
        second_byte = (remaining_bytes_leading_bits << 6) + ((code_point >> 6) & ((1 << 6) - 1))
        third_byte = (remaining_bytes_leading_bits << 6) + (code_point & ((1 << 6) - 1))
        char_encoded = [first_byte, second_byte, third_byte]
    elif num_bits <= 21:
        if code_point >= 0x110000:
            raise ValueError("utf-8 encoding only supports code points less than 0x110000")
        first_byte_leading_bits = 30 # 11110 in decimal
        first_byte = (first_byte_leading_bits << 3) + (code_point >> 18)
        remaining_bytes_leading_bits = 2 # 10 in decimal
        second_byte = (remaining_bytes_leading_bits << 6) + ((code_point >> 12) & ((1 << 6) - 1))
        third_byte = (remaining_bytes_leading_bits << 6) + ((code_point >> 6) & ((1 << 6) - 1))
        fourth_byte = (remaining_bytes_leading_bits << 6) + (code_point & ((1 << 6) - 1))
        char_encoded = [first_byte, second_byte, third_byte, fourth_byte]
    return bytes(char_encoded)


def encode_utf8_fast(char: str) -> List[bytearray]:
    code_point = ord(char)
    num_bits = code_point.bit_length()
    if num_bits <= 7:
        return ([code_point])
    elif num_bits <= 11:
        return ([192 + (code_point >> 6),
                      128 + (code_point & 63)])
    elif num_bits <= 16:
        return ([224 + (code_point >> 12),
                      128 + ((code_point >> 6) & 63),
                      128 + (code_point & 63)])
    elif num_bits <= 21:
        return ([240 + (code_point >> 18),
                      128 + ((code_point >> 12) & 63),
                      128 + ((code_point >> 6) & 63),
                      128 + (code_point & 63)])

def test_encoder():
    ranges = [(0, 0xD7FF+1), (0xE000, 0x10FFFF+1)]
    my_times = []
    lib_times = []
    for start, end in ranges:
        for code_point in range(start, end):
            char = chr(code_point)
            t = perf_counter_ns()
            my_enc = encode_utf8_fast(char)
            my_t = perf_counter_ns() - t
            t = perf_counter_ns()
            lib_enc = char.encode('utf8')
            lib_t = perf_counter_ns() - t
            assert bytes(my_enc) == lib_enc
            my_times.append(my_t)
            lib_times.append(lib_t)
    return True, my_times, lib_times

if __name__ == "__main__":
    result, my_times, lib_times = test_encoder()
    if result:
        print("Encoder implementation is correct.")
        print(f"Own implementation mean time elapsed: {np.mean(my_times)} ± {np.std(my_times)} ns")
        print(f"Library implementation mean time elapsed: {np.mean(lib_times)} ± {np.std(lib_times)} ns")