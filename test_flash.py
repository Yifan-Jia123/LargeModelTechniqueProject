import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import flash_study
import travel


class FlashTests(unittest.TestCase):
    @patch("travel.urllib.request.urlopen")
    @patch("travel.urllib.request.build_opener")
    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "mock", "TRAVELPLANNER_DIRECT": "1"})
    def test_direct_and_resume(self, opener, urlopen):
        rows = list(travel.samples(1))
        response = {"choices": [{"message": {"content": json.dumps(rows[0][2])}}]}
        opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
        with TemporaryDirectory() as tmp:
            first = flash_study.generate_all(rows, Path(tmp))
            self.assertEqual(first[0]["plan"], rows[0][2])
            self.assertEqual(flash_study.generate_all(rows, Path(tmp)), first)
        urlopen.assert_not_called()
        opener.return_value.open.assert_called_once()
        self.assertEqual(opener.call_args.args[0].proxies, {})
