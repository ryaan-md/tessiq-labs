"""Probe Modal GPU capability before committing to a pipeline design.

BoltzGen's ESMFold2 scoring step requires a CUDA 13 compatible NVIDIA driver
while its main environment is cu12, so check that on real hardware rather
than discovering it mid-run.

Scoped 2026-11-29: that requirement is real but belongs to BoltzGen's
unreleased `main`, not to the `boltzgen==0.3.2` release that
`modal/app_boltzgen.py` pins. The citations above read `README.md:100` and
`docs/esmfold2.md:70-72` in *upstream main's* tree — files that exist in no
release. No released BoltzGen has an `esmfold2_scoring` step at all (checked
across all 14 releases; see docs/TOOL_FACTS.md section 2, "There is no
version to bump to"). So this probe no longer gates anything the pipeline
runs today; it is kept because the H100/driver facts it reports are useful on
their own, and because it is the check to rerun first if `main` is ever
adopted.

    modal run modal/probe_gpu.py
"""

import modal

app = modal.App("tessiq-probe")

image = modal.Image.debian_slim(python_version="3.12")


@app.function(image=image, gpu="H100", timeout=600)
def probe() -> dict:
    import subprocess

    out: dict = {}
    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        out["nvidia_smi"] = smi.stdout.strip()
    except Exception as e:  # noqa: BLE001
        out["nvidia_smi_error"] = repr(e)

    try:
        smi2 = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
        for line in smi2.stdout.splitlines():
            if "CUDA Version" in line:
                out["smi_header"] = line.strip()
                break
    except Exception as e:  # noqa: BLE001
        out["smi_header_error"] = repr(e)

    driver = out.get("nvidia_smi", "")
    if driver:
        try:
            ver = driver.split(",")[1].strip()
            major = int(ver.split(".")[0])
            # CUDA 13 runtime needs an r580+ driver.
            out["driver_version"] = ver
            out["cuda13_capable"] = major >= 580
        except Exception as e:  # noqa: BLE001
            out["parse_error"] = repr(e)
    return out


@app.local_entrypoint()
def main() -> None:
    result = probe.remote()
    print("=== Modal GPU probe ===")
    for k, v in result.items():
        print(f"{k:20} {v}")
    verdict = result.get("cuda13_capable")
    print()
    if verdict is True:
        print("VERDICT: driver supports CUDA 13 -> no barrier to BoltzGen's")
        print("         ESMFold2 scoring step if unreleased main is ever adopted.")
    elif verdict is False:
        print("VERDICT: driver is CUDA 12 era -> BoltzGen's ESMFold2 scoring step")
        print("         would fail if unreleased main were adopted.")
    else:
        print("VERDICT: inconclusive; inspect the raw output above.")
    print()
    print("NOTE: the pinned boltzgen==0.3.2 release has no esmfold2_scoring step,")
    print("      so this verdict does not gate the pipeline as configured today.")
    print("      Scoring runs on Boltz-2 + ipsae.py. See docs/TOOL_FACTS.md")
    print('      section 2, "There is no version to bump to".')
