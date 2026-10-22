"""
Container engine: FireRed transcribes and MOSS labels speakers, in parallel.
"""


class ParallelEngine:
    def __init__(self, config):
        self._config = config
