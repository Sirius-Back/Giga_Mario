import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from caduceus_cpu import SOURCE,digest,install


class ScanSnapshot(unittest.TestCase):
    def test_digest_chain(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            out=root/"dest"
            out.mkdir()
            lib=root/"scan16.so"
            lib.write_bytes(b"fixture")
            f=root/"scan16.json"
            f.write_text(json.dumps(dict(source=digest(SOURCE),library=digest(lib))))
            pin=digest(f)
            install(root,out,pin)
            self.assertEqual(digest(lib),digest(out/lib.name))
            lib.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError,"library"):
                install(root,out,pin)
            f.write_text(json.dumps(dict(source="old",library=digest(lib))))
            with self.assertRaisesRegex(ValueError,"manifest"):
                install(root,out,pin)
            with self.assertRaisesRegex(ValueError,"source"):
                install(root,out,digest(f))
