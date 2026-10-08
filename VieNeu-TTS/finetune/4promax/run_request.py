"""Run a UI inference request in a disposable process."""
import json
import sys
from pathlib import Path
from common import HOME
from inference import synthesize

if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    if path.parent != (HOME/"requests").resolve():
        raise ValueError("Request must live in 4promax/requests")
    print(json.dumps(synthesize(**json.loads(path.read_text())),ensure_ascii=False))
