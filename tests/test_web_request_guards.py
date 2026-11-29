"""Public handler request guards exercised with the lightweight admission fakes."""

import json
import unittest
from unittest.mock import patch

from aws.handlers import web
from aws.security import digest
from test_web_admission import DDB, S3, Heavy, event, import_guard


DOMAIN = "real.example"
ORIGIN = "https://" + DOMAIN
IP = "192.0.2.1"
INSPECTION_ID = "a" * 32
LOOKUP_PATH = "/api/inspection/" + INSPECTION_ID
TOKEN = "insp-tok-01"
CROSS_SITE_ERROR = "Cross-site request rejected."
CONTENT_TYPE_ERROR = "Content-Type must be application/json."
RATE_LIMIT_ERROR = "Request limit reached; try again later."


class WebRequestGuardTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000
        self.s3, self.ddb, self.heavy = S3(), DDB(), Heavy()
        self.app = self.make_app()

    def make_app(self):
        return web.WebApplication(
            self.s3, self.ddb, bucket="test-bucket",
            clock=lambda: self.now, heavy_invoker=self.heavy,
        )

    def request(self, headers, *, domain=None, **kwargs):
        request = event(**kwargs)
        request["headers"] = headers
        if domain is not None:
            request["requestContext"]["domainName"] = domain
        return request

    def inspect(self, headers, *, domain=None, ip=IP):
        return self.request(headers, domain=domain, body={"sample_id": "flat"}, ip=ip)

    def upload(self, headers, *, domain=None):
        return self.request(
            headers, domain=domain, path="/api/upload-url",
            body={"content_type": "image/png", "size_bytes": 100},
        )

    def review(self, headers, *, domain=None):
        return self.request(
            headers, domain=domain, path="/api/review",
            body={"inspection_id": INSPECTION_ID, "cell": 2, "decision": "approve"},
        )

    def seed_inspection(self):
        payload = {
            "inspection_id": INSPECTION_ID,
            "token_hash": digest(TOKEN),
            "summary": {},
            "human_review_queue": [{"cell": 2}],
            "trace_key": "x132/results/trace.json",
            "overlay_key": "x132/results/overlay.png",
            "preview_key": "x132/results/preview.png",
            "image_key": "x132/samples/flat.png",
        }
        self.ddb.put_item(
            TableName=self.app.inspections,
            Item={
                "id": {"S": INSPECTION_ID},
                "expires_at": {"N": "2000"},
                "payload": {"S": json.dumps(payload)},
            },
        )

    def call(self, request, context=None):
        with patch.object(web, "_APP", self.app), import_guard():
            return web.handler(request, context)

    def counter_key(self, action, subject, window):
        return self.app.rate.table, f"{action}:{digest(subject)}:{window}"

    def counter_count(self, action):
        return sum(
            count for (_, ident), count in self.ddb.counts.items()
            if ident.startswith(action + ":")
        )

    def assert_error(self, result, status, message):
        self.assertEqual(result["statusCode"], status)
        self.assertEqual(json.loads(result["body"]), {"error": message})

    def assert_guard_rejects(self, request, status, message):
        items_before = dict(self.ddb.items)
        with (
            patch.object(self.ddb, "get_item", wraps=self.ddb.get_item) as get_item,
            patch.object(self.s3, "head_object", wraps=self.s3.head_object) as head_object,
            patch.object(
                self.s3, "generate_presigned_url", wraps=self.s3.generate_presigned_url,
            ) as presign,
        ):
            result = self.call(request)
        self.assert_error(result, status, message)
        self.assertEqual(self.ddb.counts, {})
        self.assertEqual(self.ddb.items, items_before)
        self.assertEqual(self.s3.reads, [])
        self.assertEqual(self.s3.posts, [])
        self.assertEqual(self.heavy.calls, [])
        get_item.assert_not_called()
        head_object.assert_not_called()
        presign.assert_not_called()

    def assert_cross_site_rejected(self, request):
        self.assert_guard_rejects(request, 403, CROSS_SITE_ERROR)

    def test_unit_cross_site_inspect_is_rejected(self):
        self.assert_cross_site_rejected(
            self.inspect({"oRiGiN": "https://other.example"}, domain=DOMAIN)
        )

    def test_unit_cross_site_upload_url_is_rejected(self):
        self.assert_cross_site_rejected(
            self.upload({"Origin": "https://other.example"}, domain=DOMAIN)
        )

    def test_unit_cross_site_review_is_rejected(self):
        self.seed_inspection()
        self.assert_cross_site_rejected(self.review(
            {"Origin": "https://other.example", "X-Inspection-Token": TOKEN}, domain=DOMAIN,
        ))

    def test_unit_cross_site_samples_without_origin_is_rejected(self):
        self.assert_cross_site_rejected(
            self.request({"sEc-FeTcH-sItE": "cross-site"}, path="/api/samples", method="GET")
        )

    def test_unit_cross_site_inspection_lookup_is_rejected(self):
        self.seed_inspection()
        self.assert_cross_site_rejected(self.request(
            {"Origin": "https://other.example", "X-Inspection-Token": TOKEN},
            domain=DOMAIN, path=LOOKUP_PATH, method="GET",
        ))

    def test_unit_null_origin_on_typeless_post_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": "null"}, domain=DOMAIN))

    def test_unit_http_origin_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": "http://" + DOMAIN}, domain=DOMAIN))

    def test_unit_origin_with_added_port_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": ORIGIN + ":443"}, domain=DOMAIN))

    def test_unit_origin_with_trailing_slash_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": ORIGIN + "/"}, domain=DOMAIN))

    def test_unit_origin_with_path_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": ORIGIN + "/page"}, domain=DOMAIN))

    def test_unit_origin_with_whitespace_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": " " + ORIGIN}, domain=DOMAIN))

    def test_unit_non_string_origin_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": None}, domain=DOMAIN))

    def test_unit_origin_without_expected_host_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": ORIGIN}))

    def test_unit_origin_comparison_ignores_case(self):
        result = self.call(self.inspect({"Origin": ORIGIN.upper()}, domain=DOMAIN))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_host_header_is_used_when_domain_name_is_missing(self):
        result = self.call(self.inspect({"Origin": ORIGIN, "hOsT": DOMAIN}))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_host_header_is_used_when_domain_name_is_empty(self):
        result = self.call(self.inspect({"Origin": ORIGIN, "Host": DOMAIN}, domain=""))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_host_header_is_used_when_domain_name_is_not_a_string(self):
        result = self.call(self.inspect({"Origin": ORIGIN, "Host": DOMAIN}, domain=42))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_non_string_host_is_not_used_as_expected_host(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": "https://42", "Host": 42}))

    def test_unit_empty_host_is_not_used_as_expected_host(self):
        self.assert_cross_site_rejected(self.inspect({"Origin": "https://", "Host": ""}))

    def test_unit_domain_name_rejects_origin_matching_only_host_header(self):
        self.assert_cross_site_rejected(self.inspect(
            {"Origin": "https://other.example", "Host": "other.example"}, domain=DOMAIN,
        ))

    def test_unit_domain_name_admits_matching_origin_despite_host_header(self):
        result = self.call(self.inspect({"Origin": ORIGIN, "Host": "other.example"}, domain=DOMAIN))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_same_site_fetch_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect(
            {"Origin": ORIGIN, "Sec-Fetch-Site": "same-site"}, domain=DOMAIN,
        ))

    def test_unit_unknown_fetch_site_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Sec-Fetch-Site": "unknown"}))

    def test_unit_non_string_fetch_site_is_rejected(self):
        self.assert_cross_site_rejected(self.inspect({"Sec-Fetch-Site": None}))

    def test_unit_fetch_site_none_is_admitted(self):
        result = self.call(self.inspect({"Sec-Fetch-Site": "none"}))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_fetch_site_is_trimmed_and_lowercased(self):
        result = self.call(self.inspect({"Sec-Fetch-Site": " \tSaMe-OrIgIn \t"}))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_same_origin_page_inspect_is_admitted(self):
        result = self.call(self.inspect({
            "Origin": ORIGIN,
            "Sec-Fetch-Site": "same-origin",
            "Content-Type": "application/json",
        }, domain=DOMAIN))
        self.assertEqual(result["statusCode"], 200)
        self.assertEqual(len(self.heavy.calls), 1)

    def test_unit_inspect_with_empty_headers_is_admitted(self):
        result = self.call(self.inspect({}))
        self.assertEqual(result["statusCode"], 200)
        self.assertEqual(len(self.heavy.calls), 1)

    def test_unit_unrecognized_route_is_not_guarded(self):
        result = self.call(self.request(
            {"Sec-Fetch-Site": "cross-site"}, path="/not-a-route", method="GET",
        ))
        self.assert_error(result, 404, "Route not found.")

    def test_unit_invalid_source_address_is_rejected_before_origin(self):
        result = self.call(self.inspect({"Origin": "null"}, domain=DOMAIN, ip="invalid"))
        self.assert_error(result, 400, "Missing or invalid source address.")

    def test_unit_origin_is_checked_before_post_body_parsing(self):
        request = self.inspect({"Origin": "null"}, domain=DOMAIN)
        request["body"] = "invalid JSON"
        with patch.object(web, "parse_body", wraps=web.parse_body) as parse_body:
            self.assert_cross_site_rejected(request)
        parse_body.assert_not_called()

    def test_unit_fetch_site_is_checked_before_get_body_parsing(self):
        request = self.request({"Sec-Fetch-Site": "cross-site"}, path="/api/samples", method="GET")
        request["body"] = "invalid JSON"
        with patch.object(web, "parse_body", wraps=web.parse_body) as parse_body:
            self.assert_cross_site_rejected(request)
        parse_body.assert_not_called()

    def test_unit_origin_is_checked_before_content_type(self):
        self.assert_cross_site_rejected(self.inspect(
            {"Origin": "null", "Content-Type": "text/plain"}, domain=DOMAIN,
        ))

    def test_unit_forbidden_exception_maps_to_exact_json_error(self):
        request_options = web.request_options
        raised = []

        def capture_exception(*args, **kwargs):
            try:
                return request_options(*args, **kwargs)
            except Exception as exc:
                raised.append(type(exc))
                raise

        with patch.object(web, "request_options", side_effect=capture_exception):
            result = self.call(self.inspect({"Origin": "null"}, domain=DOMAIN))
        self.assert_error(result, 403, CROSS_SITE_ERROR)
        self.assertEqual(result["headers"]["Content-Type"], "application/json")
        self.assertEqual([(cls.__module__, cls.__name__) for cls in raised],
                         [("aws.security", "Forbidden")])

    def test_unit_root_serves_html_for_cross_site_navigation(self):
        result = self.call(self.request({"Sec-Fetch-Site": "cross-site"}, path="/", method="GET"))
        self.assertEqual(result["statusCode"], 200)
        self.assertTrue(result["headers"]["Content-Type"].startswith("text/html"))
        self.assertIn("<!doctype html>", result["body"].lower())

    def test_unit_root_serves_html_with_foreign_origin(self):
        result = self.call(self.request(
            {"Origin": "https://other.example"}, domain=DOMAIN, path="/", method="GET",
        ))
        self.assertEqual(result["statusCode"], 200)
        self.assertTrue(result["headers"]["Content-Type"].startswith("text/html"))

    def test_unit_inspect_rejects_text_plain_without_origin(self):
        self.assert_guard_rejects(
            self.inspect({"cOnTeNt-TyPe": "text/plain"}), 400, CONTENT_TYPE_ERROR,
        )

    def test_unit_upload_url_rejects_text_plain(self):
        self.assert_guard_rejects(
            self.upload({"Content-Type": "text/plain"}), 400, CONTENT_TYPE_ERROR,
        )

    def test_unit_review_rejects_text_plain(self):
        self.seed_inspection()
        self.assert_guard_rejects(
            self.review({"Content-Type": "text/plain", "X-Inspection-Token": TOKEN}),
            400, CONTENT_TYPE_ERROR,
        )

    def test_unit_non_string_content_type_is_rejected(self):
        self.assert_guard_rejects(self.inspect({"Content-Type": None}), 400, CONTENT_TYPE_ERROR)

    def test_unit_content_type_is_checked_before_post_body_parsing(self):
        request = self.inspect({"Content-Type": "text/plain"})
        request["body"] = "invalid JSON"
        with patch.object(web, "parse_body", wraps=web.parse_body) as parse_body:
            self.assert_guard_rejects(request, 400, CONTENT_TYPE_ERROR)
        parse_body.assert_not_called()

    def test_unit_get_samples_does_not_require_json_content_type(self):
        request = self.request({"Content-Type": "text/plain"}, path="/api/samples", method="GET")
        self.assertEqual(self.call(request)["statusCode"], 200)

    def test_unit_json_content_type_with_charset_is_admitted(self):
        result = self.call(self.inspect({"Content-Type": "application/json; charset=utf-8"}))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_mixed_case_json_content_type_is_admitted(self):
        result = self.call(self.inspect({"Content-Type": "Application/JSON"}))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_json_media_type_is_trimmed(self):
        result = self.call(self.inspect({"Content-Type": " application/json ; charset=utf-8"}))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_missing_content_type_is_admitted_with_origin(self):
        result = self.call(self.inspect({"Origin": ORIGIN}, domain=DOMAIN))
        self.assertEqual(result["statusCode"], 200)

    def test_unit_second_inspect_at_same_clock_stops_before_s3_or_admission(self):
        self.assertEqual(self.call(self.inspect({}))["statusCode"], 200)
        reads_before = list(self.s3.reads)
        items_before = dict(self.ddb.items)
        self.app.samples = None  # A warm manifest cache would mask an accidental S3 read.
        result = self.call(self.inspect({}))
        self.assert_error(result, 429, RATE_LIMIT_ERROR)
        self.assertEqual(self.s3.reads, reads_before)
        self.assertEqual(self.ddb.items, items_before)
        self.assertEqual(len(self.heavy.calls), 1)
        self.assertEqual(self.counter_count("burst-inspect"), 1)

    def test_unit_start_window_is_shared_across_clients(self):
        self.assertEqual(self.call(self.inspect({}, ip=IP))["statusCode"], 200)
        self.app = self.make_app()  # Another cold app shares DynamoDB with the first.
        result = self.call(self.inspect({}, ip="192.0.2.2"))
        self.assert_error(result, 429, RATE_LIMIT_ERROR)
        self.assertEqual(len(self.heavy.calls), 1)

    def test_unit_1019_is_in_the_same_start_window_as_1000(self):
        self.assertEqual(self.call(self.inspect({}))["statusCode"], 200)
        self.now = 1019
        self.assert_error(self.call(self.inspect({})), 429, RATE_LIMIT_ERROR)
        self.assertEqual(len(self.heavy.calls), 1)

    def test_unit_1020_is_in_the_next_start_window_after_1000(self):
        self.assertEqual(self.call(self.inspect({}))["statusCode"], 200)
        self.now = 1020
        self.assertEqual(self.call(self.inspect({}))["statusCode"], 200)
        self.assertEqual(len(self.heavy.calls), 2)

    def test_unit_start_window_uses_the_global_epoch_aligned_counter_key(self):
        self.assertEqual(self.call(self.inspect({}))["statusCode"], 200)
        self.assertEqual(self.ddb.counts.get(self.counter_key("burst-inspect", "global", 33)), 1)

    def test_unit_start_window_is_consumed_before_remaining_time_check(self):
        burst_counts = []

        class LowTime:
            def get_remaining_time_in_millis(context):
                burst_counts.append(self.counter_count("burst-inspect"))
                return 11000

        result = self.call(self.inspect({}), LowTime())
        self.assert_error(result, 503, "Insufficient time remains to start inspection.")
        self.assertEqual(burst_counts, [1])

    def test_unit_start_window_database_error_fails_closed(self):
        update_item = self.ddb.update_item

        def fail_burst_update(**kwargs):
            if kwargs["Key"]["id"]["S"].startswith("burst-inspect:"):
                raise RuntimeError("start window counter is unavailable")
            return update_item(**kwargs)

        with patch.object(self.ddb, "update_item", side_effect=fail_burst_update):
            result = self.call(self.inspect({}))
        self.assert_error(result, 503, "Rate limiting is temporarily unavailable.")
        self.assertEqual(self.ddb.counts, {
            self.counter_key("inspect", IP, 0): 1,
            self.counter_key("daily-inspect", "global", 0): 1,
        })
        self.assertEqual(self.s3.reads, [])
        self.assertEqual(self.ddb.items, {})
        self.assertEqual(self.heavy.calls, [])

    def test_unit_origin_rejection_leaves_start_window_available(self):
        result = self.call(self.inspect({"Origin": "null"}, domain=DOMAIN))
        self.assert_error(result, 403, CROSS_SITE_ERROR)
        self.assertEqual(self.ddb.counts, {})
        self.assertEqual(self.call(self.inspect({}))["statusCode"], 200)
        self.assertEqual(len(self.heavy.calls), 1)

    def test_unit_content_type_rejection_leaves_start_window_available(self):
        result = self.call(self.inspect({"Content-Type": "text/plain"}))
        self.assert_error(result, 400, CONTENT_TYPE_ERROR)
        self.assertEqual(self.ddb.counts, {})
        self.assertEqual(self.call(self.inspect({}))["statusCode"], 200)
        self.assertEqual(len(self.heavy.calls), 1)

    def test_unit_two_upload_urls_at_same_clock_are_admitted(self):
        self.ddb.counts[self.counter_key("burst-inspect", "global", 33)] = 1
        self.assertEqual(self.call(self.upload({}))["statusCode"], 200)
        self.assertEqual(self.call(self.upload({}))["statusCode"], 200)
        self.assertEqual(len(self.s3.posts), 2)
        self.assertEqual(self.counter_count("burst-inspect"), 1)

    def test_unit_samples_are_admitted_in_a_full_inspect_start_window(self):
        self.ddb.counts[self.counter_key("burst-inspect", "global", 33)] = 1
        result = self.call(self.request({}, path="/api/samples", method="GET"))
        self.assertEqual(result["statusCode"], 200)
        self.assertEqual(self.counter_count("burst-inspect"), 1)

    def test_unit_review_is_admitted_in_a_full_inspect_start_window(self):
        self.seed_inspection()
        self.ddb.counts[self.counter_key("burst-inspect", "global", 33)] = 1
        result = self.call(self.review({"X-Inspection-Token": TOKEN}))
        self.assertEqual(result["statusCode"], 200)
        self.assertEqual(self.counter_count("burst-inspect"), 1)

    def test_unit_lookup_is_admitted_in_a_full_inspect_start_window(self):
        self.seed_inspection()
        self.ddb.counts[self.counter_key("burst-inspect", "global", 33)] = 1
        request = self.request({"X-Inspection-Token": TOKEN}, path=LOOKUP_PATH, method="GET")
        result = self.call(request)
        self.assertEqual(result["statusCode"], 200)
        self.assertEqual(self.counter_count("burst-inspect"), 1)

    def test_unit_per_ip_limit_rejects_before_global_limits(self):
        hourly = self.counter_key("inspect", IP, 0)
        self.ddb.counts[hourly] = 20
        self.assert_error(self.call(self.inspect({})), 429, RATE_LIMIT_ERROR)
        self.assertEqual(self.ddb.counts, {hourly: 20})

    def test_unit_daily_inspect_limit_runs_after_per_ip_and_before_start_window(self):
        daily = self.counter_key("daily-inspect", "global", 0)
        self.ddb.counts[daily] = 200
        self.assert_error(self.call(self.inspect({})), 429, RATE_LIMIT_ERROR)
        self.assertEqual(self.ddb.counts, {self.counter_key("inspect", IP, 0): 1, daily: 200})


if __name__ == "__main__":
    unittest.main()
