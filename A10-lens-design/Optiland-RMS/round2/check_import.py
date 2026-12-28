"""Check that the release importer reads the same physical parameters after website-style storage."""
import json,hashlib
from pathlib import Path
from optiland_import import loads,parse_optiland_file
p=Path('models/bassarab.optiland.json')
assert hashlib.sha256(p.read_bytes()).hexdigest()=='dc58810f5c5faac2e073fa2309421868532e57cdcb2088fba495d58bc53c3776'
text=p.read_text()
original=loads(text)
stored=json.loads(json.dumps(json.loads(text,parse_constant=str),allow_nan=False))
assert parse_optiland_file(original)==parse_optiland_file(stored)
print('v2.1.0 parser: identical physical parameters for the uploaded serialization and string-valued infinities.')
