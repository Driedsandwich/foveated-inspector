"""Cross-origin admission guards for the public inspect route; no SDK or cv2."""

import json
import unittest
from unittest.mock import patch

from aws.handlers import web
from test_web_admission import DDB, Heavy, S3


def cross_site_event(body=None, path="/api/inspect", method="POST", ip="192.0.2.1"):
    return {"rawPath": path,
            "requestContext": {"http": {"method": method, "sourceIp": ip}},
            "headers": {"origin": "https://other.example", "host": "api.example",
                        "content-type": "text/plain"},
            "body": json.dumps(body) if body is not None else None}


class CrossOriginAdmissionTests(unittest.TestCase):
    def fixture(self):
        s3, ddb, heavy = S3(), DDB(), Heavy()
        app = web.WebApplication(s3, ddb, bucket="test-bucket", clock=lambda: 1000,
                                 heavy_invoker=heavy)
        return app, s3, ddb, heavy

    def call(self, app, request):
        with patch.object(web, "_APP", app):
            return web.handler(request, None)

    def test_cross_site_inspect_is_rejected_before_worker(self):
        app, s3, _, heavy = self.fixture()
        result = self.call(app, cross_site_event({"sample_id": "flat"}))
        self.assertIn(result["statusCode"], (400, 403), "cross-site inspect was admitted")
        self.assertEqual(heavy.calls, [])
        self.assertEqual(s3.reads, [])

    def test_cross_site_inspect_spends_no_quota(self):
        app, _, ddb, _ = self.fixture()
        self.call(app, cross_site_event({"sample_id": "flat"}))
        spent = {key[1] for key in ddb.counts}
        self.assertFalse(any(name.startswith(("inspect:", "daily-inspect:")) for name in spent),
                         "cross-site inspect spent quota")


if __name__ == "__main__":
    unittest.main()
