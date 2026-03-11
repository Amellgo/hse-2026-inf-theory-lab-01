import math
from .prefix_coder import PrefixEncoderDecoder
from .prefix_code_tree import PrefixCodeTree
from ..types import SourceChar
from collections import OrderedDict
from enum import Enum
from typing import Dict


class BinaryAlphabet(str, Enum):
    zero = "0"
    one = "1"


def qrepr(p: float, q: int, prec: int) -> list[str]:
    number = int(p * q**prec)
    result = [""] * prec
    for digit in range(prec):
        result[digit] = str((number // (q**digit)) % q)
    return list(reversed(result))


class ShannonFanoEliasBinaryCoder(PrefixEncoderDecoder[SourceChar, BinaryAlphabet]):
    """
    Shannon-Fano-Elias Coder for prefix codes.

    This coder implements the Shannon-Fano-Elias coding algorithm, which
    constructs prefix codes based on the cumulative distribution function.
    For each symbol x with probability p(x), the code length is:
    l(x) = -⌈log₂(p(x))⌉ + 1
    The code is the binary representation of the modified cumulative
    probability F̄(x) = Σ_{a<x} p(a) + p(x)/2, truncated to l(x) bits.

    Attributes:
        _probabilities: Ordered dictionary mapping source symbols to their probabilities
        _cumulative_probs: Dictionary mapping symbols to their cumulative probabilities
        _modified_cumulative: Dictionary mapping symbols to their modified cumulative F̄(x)
    """

    def __init__(
        self,
        probabilities: OrderedDict[SourceChar, float],
    ) -> None:
        """
        Initialize the Shannon-Fano-Elias encoder with symbol probabilities.

        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0). The order determines
                           the cumulative probability calculation.

        Raises:
            ValueError: If probabilities don't sum to approximately 1.0
                       or if any probability is non-positive
        """
        if abs(sum(probabilities.values()) - 1.0) > 0.000001:
            raise ValueError("Probabilities must sum to 1.0")
        if any(p <= 0 for p in probabilities.values()):
            raise ValueError("Probabilities must be positive")
        self._probabilities = probabilities
        self._cumulative_probs: Dict[SourceChar, float] = {}
        self._modified_cumulative: Dict[SourceChar, float] = {}

        cum_prob = 0.0
        for sym, p in self._probabilities.items():
            self._cumulative_probs[sym] = cum_prob
            self._modified_cumulative[sym] = cum_prob + p / 2
            cum_prob += p

        super().__init__(
            list(probabilities.keys()), [BinaryAlphabet.zero, BinaryAlphabet.one]
        )

    def _build_prefix_code_tree(self) -> None:
        self._tree = PrefixCodeTree()
        self._code_table = {}
        for x, p in self._probabilities.items():
            l_x = int(math.ceil(-math.log2(p))) + 1
            f_bar = self._modified_cumulative[x]
            code = [BinaryAlphabet(digit) for digit in qrepr(f_bar, 2, l_x)]
            self._tree.insert_code(code, x)
            self._code_table[x] = code
        self._build_table_from_tree()

    @property
    def expected_code_length(self) -> float:
        """
        Calculate the expected code length.

        Returns:
            Expected number of channel symbols per source symbol,
            weighted by symbol probabilities
        """
        if not self._code_table:
            return 0.0

        total = 0.0
        for symbol, prob in self._probabilities.items():
            if symbol in self._code_table:
                total += prob * len(self._code_table[symbol])
        return total

    @property
    def entropy(self) -> float:
        """
        Calculate the Shannon entropy of the source.

        Returns:
            Shannon entropy in bits (for binary channel)
        """
        h = 0.0
        for prob in self._probabilities.values():
            if prob > 0:
                h -= prob * math.log2(prob)
        return h

    @property
    def coding_efficiency(self) -> float:
        """
        Calculate the coding efficiency.

        Returns:
            Ratio of entropy to expected code length,
            representing how close the code is to optimal
        """
        expected_len = self.expected_code_length
        if expected_len == 0:
            return 0.0
        return self.entropy / expected_len
