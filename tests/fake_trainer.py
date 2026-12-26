"""Stands in for the trainer in the queue tests: records its arguments in CROWN_WORK."""

import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    Path(os.environ["CROWN_WORK"], "seen.json").write_text(json.dumps(sys.argv[1:]))
