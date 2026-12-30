import errno
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import zsv


def busy(path):
    return OSError(errno.ENOTEMPTY,"Directory not empty",path)


class Publication(unittest.TestCase):
    @patch("zsv.time.sleep")
    def test_transient_directory_entry(self,wait):
        directory=Mock()
        directory.name="own-directory"
        directory.cleanup.side_effect=busy(directory.name)
        with patch("zsv.os.rmdir",side_effect=[busy(directory.name),None]) as remove:
            zsv._cleanup(directory)
        self.assertEqual(wait.call_count,2)
        self.assertEqual(remove.call_count,2)
        directory.cleanup.assert_called_once()

    @patch("zsv.time.sleep")
    def test_never_hide_permanent_or_unrelated_errors(self,wait):
        directory=Mock()
        directory.name="own-directory"
        directory.cleanup.side_effect=busy(directory.name)
        with patch("zsv.os.rmdir",side_effect=busy(directory.name)) as remove:
            with self.assertRaises(OSError):
                zsv._cleanup(directory)
            self.assertEqual(remove.call_count,3)
        for error in (busy("other"),PermissionError(errno.EACCES,"Denied",directory.name)):
            directory.cleanup.side_effect=error
            with patch("zsv.os.rmdir") as remove:
                with self.assertRaises(OSError):
                    zsv._cleanup(directory)
                remove.assert_not_called()

    def test_no_overwrite_or_partial_publication(self):
        with TemporaryDirectory() as tmp:
            out=Path(tmp)
            with self.assertRaises(ValueError):
                zsv.save(out,[{"a":1},{"a":2,"unexpected":3}])
            self.assertEqual(list(out.iterdir()),[])
            zsv.save(out,[{"a":1}])
            scores=out/"scores.tsv"
            sha=hashlib.sha256(scores.read_bytes()).hexdigest()
            with self.assertRaises(FileExistsError):
                zsv.save(out,[{"a":2}])
            self.assertEqual(json.loads((out/"manifest.json").read_text())["scores_sha256"],sha)
            self.assertEqual(hashlib.sha256(scores.read_bytes()).hexdigest(),sha)
