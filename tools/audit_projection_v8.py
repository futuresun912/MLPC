"""Verify both stages for V8. Check exact agreement on the first 30 cases."""
from argparse import ArgumentParser
from pathlib import Path

if __package__:
    from .audit_projection_v7 import ROOT, audit
else:
    from audit_projection_v7 import ROOT, audit

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT/'results/v8')
    audit(parser.parse_args().directory, list(range(38401, 38416)), list(range(40101, 40116)))
