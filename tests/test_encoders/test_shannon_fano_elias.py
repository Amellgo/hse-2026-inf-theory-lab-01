import pytest
import math
from collections import OrderedDict
from codinglab.encoders.shannon_fano_elias import ShannonFanoEliasBinaryCoder, BinaryAlphabet

class TestShannonFanoEliasBinaryCoder:
    @pytest.fixture
    def ordered_probs(self):
        d = OrderedDict()
        d["A"] = 0.5
        d["B"] = 0.25
        d["C"] = 0.25
        return d

    def test_code_table(self, ordered_probs):
        encoder = ShannonFanoEliasBinaryCoder(ordered_probs)
        # A: ceil(1)+1 = 2
        # B: ceil(2)+1 = 3
        # C: ceil(2)+1 = 3
        assert len(encoder.code_table["A"]) == 2
        assert len(encoder.code_table["B"]) == 3
        assert len(encoder.code_table["C"]) == 3

    def test_modified_cumulative_calc(self, ordered_probs):
        encoder = ShannonFanoEliasBinaryCoder(ordered_probs)
        # A: F_bar = 0 + 0.5/2 = 0.25
        # B: F_bar = 0.5 + 0.25/2 = 0.625
        assert encoder._modified_cumulative["A"] == 0.25
        assert encoder._modified_cumulative["B"] == 0.625

    def test_negative_probability(self):
        probs = OrderedDict([("A", 1.1), ("B", -0.1)])
        with pytest.raises(ValueError, match="Probabilities must be positive"):
            ShannonFanoEliasBinaryCoder(probs)

    def test_sum_not_one(self):
        probs = OrderedDict([("A", 0.5), ("B", 0.4)])
        with pytest.raises(ValueError, match="Probabilities must sum to 1.0"):
            ShannonFanoEliasBinaryCoder(probs)
    
    def test_bin(self):
        # p=0.5, тогда F_bar["A"] = 0.25, что в двоичной системе 0.01
        # l(x) = ceil(-log2(0.5)) + 1 = 1 + 1 = 2
        # Ожидаемый код: "A": ["0", "1"], "B": ["1", "1"]
        dist = OrderedDict([("A", 0.5), ("B", 0.5)])
        encoder = ShannonFanoEliasBinaryCoder(dist)
        assert encoder.code_table["A"] == [BinaryAlphabet.zero, BinaryAlphabet.one]
        assert encoder.code_table["B"] == [BinaryAlphabet.one, BinaryAlphabet.one]

    def test_order_matters(self):
        d1 = OrderedDict([("A", 0.7), ("B", 0.3)])
        d2 = OrderedDict([("B", 0.3), ("A", 0.7)])        
        enc1 = ShannonFanoEliasBinaryCoder(d1)
        enc2 = ShannonFanoEliasBinaryCoder(d2)
        assert enc1.code_table["A"] != enc2.code_table["A"]

    def test_decode(self, ordered_probs):
        encoder = ShannonFanoEliasBinaryCoder(ordered_probs)
        msg = ["B", "A", "C"]
        encoded = encoder.encode(msg)
        assert encoder.decode(encoded) == msg