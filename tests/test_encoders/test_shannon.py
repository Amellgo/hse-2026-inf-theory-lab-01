import pytest
import math
from codinglab.encoders.shannon import ShannonEncoder

class TestShannonEncoder:
    @pytest.fixture
    def prob_dist(self):
        return {"A": 0.5, "B": 0.3, "C": 0.2}

    def test_code_table(self, prob_dist):
        encoder = ShannonEncoder(prob_dist, ["0", "1"])        
        # A: ceil(1.0) = 1
        # B: ceil(1.73) = 2
        # C: ceil(2.32) = 3
        assert len(encoder.code_table["A"]) == 1
        assert len(encoder.code_table["B"]) == 2
        assert len(encoder.code_table["C"]) == 3

    def test_sum_not_one(self):
        with pytest.raises(ValueError, match="Probabilities must sum to 1.0"):
            ShannonEncoder({"A": 0.5, "B": 0.1}, ["0", "1"])
    
    def test_bin(self):
        probs = {"A": 0.5, "B": 0.5}
        encoder = ShannonEncoder(probs, ["0", "1"])
        assert encoder.code_table["A"] == ["0"]
        assert encoder.code_table["B"] == ["1"]

    def test_decode(self, prob_dist):
        encoder = ShannonEncoder(prob_dist, ["0", "1"])
        msg = ["B", "A", "C"]
        encoded = encoder.encode(msg)
        assert encoder.decode(encoded) == msg

