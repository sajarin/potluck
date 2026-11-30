"""Answer questions with llama.cpp: one quantised Gemma plus LoRA adapters.

The server loads every adapter once. Each request states a scale for every
loaded adapter (1 for the ones it wants, 0 for the rest), so "which notes does
the model know" is a field of the request rather than a property of the loaded
model. Turning a node off is asking with its adapter at scale 0.

Standard library only: the answering machine needs neither PyTorch nor numpy.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


def gemma_prompt(question: str) -> str:
    """One user turn in Gemma's chat format; llama.cpp adds ``<bos>`` itself.

    Same text as D2L's chat template renders for a single user message.
    """
    return f"<start_of_turn>user\n{question.strip()}<end_of_turn>\n<start_of_turn>model\n"


@dataclass
class Answer:
    text: str
    seconds: float
    tokens: int
    tokens_per_second: float


class LlamaServer:
    """A local ``llama-server`` process holding the base model and its adapters."""

    def __init__(
        self,
        binary: str | Path,
        model: str | Path,
        adapters: list[str | Path],
        *,
        port: int = 8089,
        threads: int | None = None,
        context: int = 1024,
        mmap: bool = True,
        log_path: str | Path | None = None,
    ) -> None:
        self.binary = Path(binary)
        self.model = Path(model)
        self.adapters = [Path(a) for a in adapters]
        self.port = port
        self.threads = threads or os.cpu_count() or 1
        self.context = context
        self.mmap = mmap
        self.log_path = Path(log_path) if log_path else None
        self.process: subprocess.Popen | None = None
        self._log = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def command(self) -> list[str]:
        args = [
            str(self.binary),
            "--model", str(self.model),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--threads", str(self.threads),
            "--ctx-size", str(self.context),
            "--parallel", "1",
        ]  # fmt: skip
        if self.adapters:
            args += ["--lora", ",".join(str(a) for a in self.adapters)]
        if not self.mmap:
            args.append("--no-mmap")
        return args

    def start(self, timeout: float = 300.0) -> float:
        """Start the server and return the seconds until it answers health checks."""
        if self.process is not None:
            raise RuntimeError("server already started")
        env = dict(os.environ)
        libs = str(self.binary.parent)
        env["LD_LIBRARY_PATH"] = libs + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        self._log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        started = time.perf_counter()
        self.process = subprocess.Popen(self.command(), env=env, stdout=self._log, stderr=subprocess.STDOUT)
        while time.perf_counter() - started < timeout:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.process.returncode}; see {self.log_path}")
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=2) as response:
                    if response.status == 200:
                        return round(time.perf_counter() - started, 2)
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.1)
        self.stop()
        raise TimeoutError(f"llama-server not healthy after {timeout}s")

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None
        if self._log not in (None, subprocess.DEVNULL):
            self._log.close()
        self._log = None

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def _request(self, path: str, payload: dict | None = None) -> dict | list:
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(
            f"{self.url}{path}", data=data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())

    def loaded_adapters(self) -> list[dict]:
        """Adapter ids and paths as the server numbered them."""
        return self._request("/lora-adapters")

    def tokenize(self, text: str) -> list[int]:
        return self._request("/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]

    def answer(self, question: str, adapter_ids: list[int] | None = None, max_new_tokens: int = 24) -> Answer:
        """Greedy answer using only the adapters in ``adapter_ids`` (none: plain Gemma)."""
        wanted = set(adapter_ids or [])
        unknown = wanted - set(range(len(self.adapters)))
        if unknown:
            raise ValueError(f"adapter ids {sorted(unknown)} are not loaded")
        started = time.perf_counter()
        result = self._request(
            "/completion",
            {
                "prompt": gemma_prompt(question),
                "n_predict": max_new_tokens,
                "temperature": 0,
                "cache_prompt": False,
                # Every loaded adapter gets an explicit scale: llama-server treats
                # an empty list as "use the server-wide scales", not as "none".
                "lora": [{"id": i, "scale": 1.0 if i in wanted else 0.0} for i in range(len(self.adapters))],
            },
        )
        timings = result.get("timings", {})
        return Answer(
            text=result["content"].strip(),
            seconds=round(time.perf_counter() - started, 2),
            tokens=int(timings.get("predicted_n", 0)),
            tokens_per_second=round(float(timings.get("predicted_per_second", 0.0)), 1),
        )

    def rss_gb(self) -> float:
        """Resident memory of the server process, from /proc."""
        if self.process is None:
            return 0.0
        for line in Path(f"/proc/{self.process.pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024**2, 2)
        return 0.0
