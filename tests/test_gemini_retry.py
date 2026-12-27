import threading
import unittest
from datetime import datetime, timezone

from legal_contract_risk_analyzer.gemini_retry import (
    GeminiRequestGate,
    has_successful_gemini_result,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeResponse:
    def __init__(self, status_code=429, headers=None):
        self.status_code = status_code
        self.headers = headers or {}


class FakeRateLimitError(Exception):
    def __init__(self, *, details=None, headers=None, code=429):
        super().__init__("rate limited")
        self.code = code
        self.details = details or {}
        self.response = FakeResponse(status_code=code, headers=headers)


def make_gate(clock, **options):
    return GeminiRequestGate(
        clock=clock.monotonic,
        sleep=clock.sleep,
        wall_clock=lambda: datetime(2026, 12, 27, tzinfo=timezone.utc),
        **options,
    )


class GeminiRequestGateTests(unittest.TestCase):
    def test_waits_minimum_interval_between_successful_requests(self):
        clock = FakeClock()
        gate = make_gate(clock)
        request_starts = []

        gate.run(lambda: request_starts.append(clock.monotonic()) or "first")
        gate.run(lambda: request_starts.append(clock.monotonic()) or "second")

        self.assertEqual(request_starts, [0.0, 5.0])
        self.assertEqual(clock.sleeps, [5.0])

    def test_serializes_concurrent_requests(self):
        clock = FakeClock()
        gate = make_gate(clock)
        active = 0
        max_active = 0
        starts = []
        state_lock = threading.Lock()

        def make_request():
            def request():
                nonlocal active, max_active
                with state_lock:
                    active += 1
                    max_active = max(max_active, active)
                    starts.append(clock.monotonic())
                with state_lock:
                    active -= 1
                return "ok"

            return request

        threads = [threading.Thread(target=gate.run, args=(make_request(),)) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2)

        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(max_active, 1)
        self.assertEqual(sorted(starts), [0.0, 5.0])

    def test_retries_429_with_exponential_delays_and_bounded_attempts(self):
        clock = FakeClock()
        gate = make_gate(clock, max_retries=3)
        attempts = []

        def request():
            attempts.append(clock.monotonic())
            raise FakeRateLimitError()

        with self.assertRaises(FakeRateLimitError):
            gate.run(request)

        self.assertEqual(len(attempts), 4)
        self.assertEqual(clock.sleeps, [5.0, 10.0, 20.0])

    def test_retry_after_header_takes_precedence_over_exponential_delay(self):
        clock = FakeClock()
        gate = make_gate(clock)
        attempts = 0

        def request():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise FakeRateLimitError(headers={"Retry-After": "9"})
            return "completed"

        self.assertEqual(gate.run(request), "completed")
        self.assertEqual(clock.sleeps, [9.0])

    def test_reads_google_retry_info_duration(self):
        clock = FakeClock()
        gate = make_gate(clock)
        attempts = 0

        def request():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise FakeRateLimitError(
                    details={
                        "error": {
                            "details": [
                                {
                                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                                    "retryDelay": "13.5s",
                                }
                            ]
                        }
                    }
                )
            return "completed"

        self.assertEqual(gate.run(request), "completed")
        self.assertEqual(clock.sleeps, [13.5])

    def test_does_not_retry_non_429_errors(self):
        clock = FakeClock()
        gate = make_gate(clock)
        attempts = []

        def request():
            attempts.append(1)
            raise FakeRateLimitError(code=503)

        with self.assertRaises(FakeRateLimitError):
            gate.run(request)

        self.assertEqual(len(attempts), 1)
        self.assertEqual(clock.sleeps, [])

    def test_successful_clause_results_are_reused_and_errors_are_retryable(self):
        self.assertTrue(has_successful_gemini_result({"risk_level": "MEDIUM"}))
        self.assertFalse(has_successful_gemini_result({"error": "temporary 429"}))
        self.assertFalse(has_successful_gemini_result(None))


if __name__ == "__main__":
    unittest.main()
