import pytest
import math
from codinglab.encoders.huffman import BinaryHuffmanEncoder, BinaryAlphabet

class TestBinaryHuffmanEncoder:
    @pytest.fixture
    def freq_dist(self):
        return {"A": 0.5, "B": 0.25, "C": 0.25}

    def test_code_table(self, freq_dist):
        encoder = BinaryHuffmanEncoder(freq_dist)
        
        assert len(encoder.code_table["A"]) == 1
        assert len(encoder.code_table["B"]) == 2
        assert len(encoder.code_table["C"]) == 2

    def test_bin(self, freq_dist):
        encoder = BinaryHuffmanEncoder(freq_dist)
        
        assert encoder.code_table["A"] == [BinaryAlphabet.zero]
        assert encoder.code_table["B"] == [BinaryAlphabet.one, BinaryAlphabet.zero]
        assert encoder.code_table["C"] == [BinaryAlphabet.one, BinaryAlphabet.one]

    def test_decode(self, freq_dist):
        encoder = BinaryHuffmanEncoder(freq_dist)
        msg = ["B", "A", "C"]
        encoded = encoder.encode(msg)
        assert encoder.decode(encoded) == msg



    def test_metrics(self, freq_dist):
        encoder = BinaryHuffmanEncoder(freq_dist)
        # Энтропия: -0.5*log2(0.5) - 0.25*log2(0.25) * 2 = 0.5 + 0.5 + 0.5 = 1.5
        # Длина: 1*0.5 + 2*0.25 + 2*0.25 = 1.5
        assert math.isclose(encoder.entropy, 1.5)
        assert math.isclose(encoder.expected_code_length, 1.5)
        assert math.isclose(encoder.coding_efficiency, 1.0)
