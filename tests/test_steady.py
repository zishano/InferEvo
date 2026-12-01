import json
import tempfile
import unittest
from pathlib import Path

from adapters import steady, workloads


def _result(rows, ttft, tpot):
    return "".join(json.dumps({"request_id": r["request_id"], "arrival_time": r["arrival_time"], "sub_requests": [
        dict(s, token_latency=[ttft] + [tpot] * (s["output_tokens"] - 1)) for s in r["sub_requests"]]}) + "\n"
        for r in rows)


class SteadyTests(unittest.TestCase):
    def test_window_metrics_and_capacity(self):
        rows = workloads.tiled(3, rate=20.0, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.jsonl"
            p.write_text(_result(rows, 0.5, 0.01))
            m = steady.metrics(p, 16, {"ttft_s": 2.0, "tpot_s": 0.05})
        self.assertTrue(m["stable"])
        self.assertEqual(m["slo_attainment"], 1.0)
        self.assertAlmostEqual(m["offered_rate"], 20.0, delta=4.0)
        fake = lambda r: {"stable": True, "slo_attainment": 1.0 if r <= 7.3 else 0.5}
        self.assertAlmostEqual(steady.capacity(fake, 1.0, 4.0, steps=12)["rate"], 7.3, delta=0.05)

    def test_capacity_capped_by_measured_service_rate(self):
        # Passes at 21.43 nominal, overloaded at 22: the overloaded probe
        # completes 21.26 req/s of prefill -> capacity 21.26 (D30).
        ok = {"stable": True, "slo_attainment": 1.0, "offered_rate": 21.32, "tokens_per_s_gpu": 170.0,
              "service_tokens_per_s": {"prefill_tokens_per_s": 21.15 * 8192, "decode_tokens_per_s": 21.2 * 1024}}
        bad = {"stable": False, "slo_attainment": 0.4, "offered_rate": 21.91,
               "service_tokens_per_s": {"prefill_tokens_per_s": 21.26 * 8192, "decode_tokens_per_s": 21.3 * 1024}}
        overflow = {"stable": False, "slo_attainment": 0.0, "offered_rate": 40.0}
        cap = {"rate": 21.43, "at_rate": ok, "probes": {"21.43": ok, "22.0": bad, "40.0": overflow}}
        out = steady.cap_by_service(cap, 8192, 1024)
        self.assertAlmostEqual(out["rate"], 21.26)
        self.assertEqual(out["probe_rate"], 21.43)
        self.assertAlmostEqual(out["at_rate"]["tokens_per_s_gpu"], 170.0 * 21.26 / 21.32)
        # A failing probe that is not saturated (service >= capacity) does not bind.
        lat = dict(bad, service_tokens_per_s={"prefill_tokens_per_s": 21.9 * 8192, "decode_tokens_per_s": 21.9 * 1024})
        self.assertEqual(steady.cap_by_service(dict(cap, probes={"21.43": ok, "22.0": lat}), 8192, 1024)["rate"], 21.43)

    def test_decode_backlog_is_a_queue(self):
        # Calls wait longer and longer for a decode slot (the 2nd-token gap):
        # TTFT and mean TPOT stay within SLO, yet the system is not stable.
        rows = workloads.fixed(90, rate=10.0, isl=100, osl=100, seed=3)
        body = "".join(json.dumps({"request_id": r["request_id"], "arrival_time": r["arrival_time"], "sub_requests": [
            dict(s, token_latency=[0.2, 0.01 + 0.05 * i] + [0.01] * 98) for s in r["sub_requests"]]}) + "\n"
            for i, r in enumerate(rows))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.jsonl"
            p.write_text(body)
            m = steady.metrics(p, 16, {"ttft_s": 2.0, "tpot_s": 0.05})
        self.assertEqual(m["queue"], "decode")
        self.assertFalse(m["stable"])
        self.assertEqual(m["ttft_violation"], 0.0)

    def test_zero_gap_tokens_invalidate_a_run(self):
        rows = workloads.fixed(60, rate=10.0, isl=100, osl=50, seed=4)
        body = "".join(json.dumps({"request_id": r["request_id"], "arrival_time": r["arrival_time"], "sub_requests": [
            dict(s, token_latency=[0.2] + [0.01] * 9 + [0.0] * 40) for s in r["sub_requests"]]}) + "\n" for r in rows)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.jsonl"
            p.write_text(body)
            m = steady.metrics(p, 16, {"ttft_s": 2.0, "tpot_s": 0.05})
        self.assertEqual(m["queue"], "invalid")
        self.assertFalse(steady.meets(m))

    def test_long_input_ranges(self):
        rows = workloads.long_input(200, rate=1.0, seed=2)
        ins = [r["sub_requests"][0]["input_tokens"] for r in rows]
        self.assertTrue(4096 <= min(ins) and max(ins) <= 32768)


if __name__ == "__main__":
    unittest.main()
