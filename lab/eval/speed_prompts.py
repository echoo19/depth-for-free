"""The 20 fixed prompts for the tokens/sec metric (SPEC 8.5).

Written by hand for this experiment: ordinary Python beginnings of varied length. They are not
taken from HumanEval, MBPP or the training corpus. Do not edit after PLAN_LOCK: the speed
numbers of all models must come from the same prompts.
"""

SPEED_PROMPTS = [
    "def merge_sorted_lists(a, b):\n    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n",
    "import os\nimport sys\n\n\ndef walk_python_files(root):\n    \"\"\"Yield the path of every .py file below root.\"\"\"\n",
    "class LRUCache:\n    \"\"\"A least-recently-used cache with a fixed capacity.\"\"\"\n\n    def __init__(self, capacity):\n",
    "def parse_ini(text):\n    \"\"\"Parse INI-formatted text into a dict of sections.\"\"\"\n    sections = {}\n",
    "import json\n\n\ndef load_config(path, defaults=None):\n    \"\"\"Load a JSON config file and fill in default values.\"\"\"\n",
    "def levenshtein(a: str, b: str) -> int:\n    \"\"\"Edit distance between two strings.\"\"\"\n",
    "class Matrix:\n    def __init__(self, rows):\n        self.rows = [list(r) for r in rows]\n\n    def __matmul__(self, other):\n",
    "import re\n\nTOKEN_RE = re.compile(r\"\\s*(?:(\\d+\\.?\\d*)|(.))\")\n\n\ndef tokenize(expression):\n    \"\"\"Split an arithmetic expression into numbers and operators.\"\"\"\n",
    "def binary_search(items, target):\n    lo, hi = 0, len(items) - 1\n    while lo <= hi:\n",
    "from dataclasses import dataclass\n\n\n@dataclass\nclass Point:\n    x: float\n    y: float\n\n    def distance_to(self, other):\n",
    "def flatten(nested):\n    \"\"\"Flatten arbitrarily nested lists into a flat list.\"\"\"\n    result = []\n",
    "import csv\n\n\ndef read_table(path):\n    \"\"\"Read a CSV file into a list of dicts, converting numeric columns.\"\"\"\n    with open(path, newline=\"\") as f:\n",
    "class Stack:\n    \"\"\"A simple stack backed by a list.\"\"\"\n\n    def __init__(self):\n        self._items = []\n\n    def push(self, item):\n",
    "def topological_sort(graph):\n    \"\"\"Return the nodes of a DAG (dict node -> list of successors) in topological order.\"\"\"\n",
    "import argparse\n\n\ndef build_parser():\n    parser = argparse.ArgumentParser(description=\"Resize images in a folder\")\n",
    "def format_duration(seconds):\n    \"\"\"Format a number of seconds as a human readable string such as '1 hour, 2 minutes'.\"\"\"\n",
    "import unittest\n\n\ndef is_palindrome(s):\n    s = ''.join(c.lower() for c in s if c.isalnum())\n    return s == s[::-1]\n\n\nclass TestPalindrome(unittest.TestCase):\n",
    "def sieve(n):\n    \"\"\"Return all primes below n.\"\"\"\n    is_prime = [True] * n\n",
    "import datetime as dt\n\n\ndef business_days_between(start, end):\n    \"\"\"Count weekdays between two dates, excluding the end date.\"\"\"\n",
    "class EventEmitter:\n    def __init__(self):\n        self._handlers = {}\n\n    def on(self, event, handler):\n",
]

assert len(SPEED_PROMPTS) == 20
