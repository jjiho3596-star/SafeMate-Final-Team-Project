"""safemate_setup.py 환경 점검 판정 회귀 테스트 (오프라인)

핵심 요약
- Colab T4 실측에서 `--ollama-probe`의 실제 호출이 실패했는데(verdict.ok=False) Ollama 항목과 전체 점검이 '통과'로 남았다.
- 이 파일은 Ollama 판정만 검사한다. `device_utils.ollama_report()`를 가짜 보고서로 바꾸고, 임베딩·RAG 점검도 가짜 결과로 막는다.
  (실제 모델·Ollama·네트워크를 쓰지 않는다)
- 실행: python test_safemate_setup.py
"""

# %% 공통 라이브러리와 가짜 보고서
# 핵심 요약: 실제 ollama_report() 반환 모양과 같은 키를 가진 가짜 보고서를 만든다.
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import safemate_setup as setup


def fake_report(*, running=True, installed=True, probe=None, verdict=None, before="not_loaded", after=None):
    """device_utils.ollama_report() 모양의 가짜 보고서"""
    return {"server": "http://127.0.0.1:11434", "model": "qwen2.5:3b", "server_running": running,
            "model_installed": installed, "before": {"state": before}, "probe": probe,
            "after": {"state": after} if after else None, "cli": None,
            "verdict": verdict or {"ok": True, "reason": "요청한 상태 확인을 마쳤습니다."}}


PROBE_FAILED = fake_report(probe={"status": "llm_unavailable", "code": "inference_timeout", "message": "응답 시간 초과", "seconds": 120.0},
                           verdict={"ok": False, "reason": "실제 호출에 실패했습니다. (llm_unavailable)"}, after="gpu_memory_full")
PROBE_OK = fake_report(probe={"status": "ok", "seconds": 3.1}, verdict={"ok": True, "reason": "실제 호출과 호출 직후 장치 측정을 마쳤습니다."},
                       after="gpu_memory_full")


# %% Ollama 판정 테스트
# 핵심 요약: 실제 호출을 요청했으면 호출 성공(verdict.ok)까지 확인해야 통과다. 요청하지 않은 기존 판정은 그대로다.
class ST_OllamaVerdict(unittest.TestCase):

    def check(self, report, probe):
        with mock.patch("device_utils.ollama_report", return_value=report) as called:
            row = setup.check_ollama(probe, "cuda")
        called.assert_called_once_with(probe=probe)
        return row

    def run_main(self, report, *args):
        """main() 전체를 실행하되 임베딩·RAG·패키지 점검은 가짜 통과로 막고, 보고서는 임시 폴더에 쓴다."""
        (setup.ROOT / ".safemate").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=setup.ROOT / ".safemate") as tmp, \
                mock.patch.object(setup, "REPORT_PATH", Path(tmp) / "setup_report.json"), \
                mock.patch.object(setup, "check_packages", return_value=[]), \
                mock.patch.object(setup, "check_embedding", return_value=(setup.item("임베딩 장치", setup.OK, "가짜"), "cuda")), \
                mock.patch.object(setup, "check_rag", return_value=setup.item("RAG 색인", setup.OK, "가짜")), \
                mock.patch("device_utils.ollama_report", return_value=report), \
                mock.patch("builtins.print"):
            code = setup.main(list(args))
            saved = json.loads((Path(tmp) / "setup_report.json").read_text(encoding="utf-8"))
        return code, saved

    def test_ST01_failed_probe_fails_the_ollama_item(self):
        """ST01 --ollama-probe의 실제 호출이 실패하면(verdict.ok=False) Ollama 항목은 실패, 전체 점검도 실패(종료 코드 1).
        실패 상태·걸린 시간을 보고서에 남기고 콜드 스타트 안내를 붙인다 (수정 전: 서버·모델만 보고 '통과')"""
        row = self.check(PROBE_FAILED, True)
        self.assertEqual(row["status"], setup.FAIL)
        self.assertEqual(row["detail"]["probe"]["status"], "llm_unavailable")
        self.assertIn("실제 호출 실패", row["message"])
        self.assertTrue(any("처음" in hint and "--ollama-probe" in hint for hint in row["detail"]["hints"]))
        code, saved = self.run_main(PROBE_FAILED, "--ollama-probe")
        self.assertEqual(code, 1)
        self.assertFalse(saved["ok"])
        self.assertIn("Ollama", saved["failed"])

    def test_ST02_successful_probe_passes(self):
        """ST02 실제 호출 성공(verdict.ok=True) → 통과, 종료 코드 0"""
        self.assertEqual(self.check(PROBE_OK, True)["status"], setup.OK)
        code, saved = self.run_main(PROBE_OK, "--ollama-probe")
        self.assertEqual((code, saved["ok"]), (0, True))

    def test_ST03_without_probe_keeps_previous_verdict(self):
        """ST03 (보존) 실제 호출을 요청하지 않으면 서버 실행·모델 설치만으로 통과한다(모델 미적재는 실패가 아님)"""
        self.assertEqual(self.check(fake_report(), False)["status"], setup.OK)
        code, _ = self.run_main(fake_report())
        self.assertEqual(code, 0)

    def test_ST04_server_down_or_model_missing_fails(self):
        """ST04 (보존) 서버 꺼짐 → 실패, 모델 없음 → 실패 + 'ollama pull' 안내 (자동으로 내려받지 않음)"""
        down = fake_report(running=False, installed=False, verdict={"ok": False, "reason": "확인 못함"})
        self.assertEqual(self.check(down, False)["status"], setup.FAIL)
        missing = fake_report(installed=False, verdict={"ok": False, "reason": "확인 못함"})
        row = self.check(missing, False)
        self.assertEqual(row["status"], setup.FAIL)
        self.assertTrue(any("ollama pull" in hint for hint in row["detail"]["hints"]))

    def test_ST05_no_ollama_skips(self):
        """ST05 (보존) --no-ollama면 Ollama를 확인하지 않고 건너뜀으로 남긴다(실패 아님)"""
        with mock.patch("device_utils.ollama_report") as called:
            code, saved = self.run_main(PROBE_FAILED, "--no-ollama")
        called.assert_not_called()
        self.assertEqual(code, 0)
        self.assertEqual(next(r for r in saved["items"] if r["name"] == "Ollama")["status"], setup.SKIP)


if __name__ == "__main__":
    unittest.main()
