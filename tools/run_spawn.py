#!/usr/bin/env python3
"""Run a script with the multiprocessing start method set to 'spawn'.

Usage: python tools/run_spawn.py SCRIPT [ARGS...]
Needed because lhotse's forked feature-extraction workers crash with torch 2.15.
"""
import multiprocessing as mp
import os
import runpy
import sys

if __name__ == "__main__":
    mp.set_start_method("spawn")
    script = sys.argv[1]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
