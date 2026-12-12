"""Run the established independent graph/window/scaffold audit on this sweep."""

import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "_independent_window_audit.py"

spec = importlib.util.spec_from_file_location("independent_audit", SOURCE)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.HERE = HERE

if __name__ == "__main__":
    module.main()
