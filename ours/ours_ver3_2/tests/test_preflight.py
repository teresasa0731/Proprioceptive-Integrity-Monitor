from pathlib import Path
import hashlib,json
from ours.ours_ver3_2.checks.equivalence import run_equivalence
from ours.ours_ver3_2.checks.preflight import PACKAGE,find_zero_phase_replays

def test_frozen_hashes():
    manifest=json.loads((PACKAGE/'checks/frozen_hashes.json').read_text())
    for relative,expected in manifest['frozen_files'].items():
        assert hashlib.sha256((PACKAGE/relative).read_bytes()).hexdigest()==expected

def test_no_zero_phase_replays():assert find_zero_phase_replays()==[]
def test_equivalence():assert run_equivalence(verbose=False)['status']=='PASS'
