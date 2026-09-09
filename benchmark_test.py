"""
Run benchmark comparison - Optimized for Maximum Performance Testing.
Tests multiple QPS rates to find saturation point and peak throughput.
"""

import os
import time
import subprocess

# Configuration - Optimized for max performance testing
TOTAL_SECONDS = 120  # Longer test for stable results
QPS_RATES = [1, 3, 5, 8, 12, 16, 20]  # Find saturation point

# Test configurations
CONFIGS = {
    "W16A16": "OscarGD6/qwen2-vl-audio-prompt-coco-merged",
    "W8A8": "OscarGD6/qwen2-vl-audio-prompt-coco-merged-SmoothQuant-W8A8-G128",
    "W4A16": "OscarGD6/qwen2-vl-audio-prompt-coco-merged-W4A16-G128"
}


def run_benchmark(model, qps, num_prompts, result_dir, log_file):
    """Run a single benchmark configuration."""

    cmd = [
        "vllm", "bench", "serve",
        "--backend", "openai-chat",
        "--endpoint-type", "openai-chat",
        "--model", model,
        "--endpoint", "/v1/chat/completions",
        "--dataset-name", "hf",
        "--dataset-path", "OscarGD6/audio-prompt-coco-balanced",
        "--hf-split", "train",
        "--hf-output-len", "32",
        "--num-prompts", str(num_prompts),
        "--request-rate", str(qps),
        "--max-concurrency", "160",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,90,95,99",
        "--save-result",
        "--save-detailed",
        "--result-dir", result_dir,
        "--ready-check-timeout-sec", "60",
    ]

    print(f"Running: {' '.join(cmd)}")

    # Run the benchmark and save output
    with open(log_file, 'w') as f:
        try:
            result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                  text=True, timeout=600)  # 10 minute timeout
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            print(f"Benchmark timed out for {variant} QPS {qps}")
            return False
        except Exception as e:
            print(f"Error running benchmark: {e}")
            return False

def main():
    """Run the full benchmark comparison."""

    # Create output directories
    os.makedirs("logs/text", exist_ok=True)
    os.makedirs("logs/json", exist_ok=True)

    ts = int(time.time())

    total_runs = len(CONFIGS) * len(QPS_RATES)
    current_run = 0

    print(f"Starting benchmark comparison with {len(CONFIGS)} variants and {len(QPS_RATES)} QPS rates")
    print(f"Total runs: {total_runs}")
    print("=" * 60)

    for variant, model_path in CONFIGS.items():
        print(f"\n🔧 Testing {variant}")

        for qps in QPS_RATES:
            current_run += 1
            num_prompts = int(TOTAL_SECONDS * qps)

            print(f"\n  📊 Run {current_run}/{total_runs}: {variant} at {qps} QPS ({num_prompts} prompts)")

            # Setup paths using the same format as your current structure
            qps_str = str(qps).replace(".", "_")  # Safe filename
            log_file = f"logs/text/{variant}_{qps_str}.log"
            result_dir = f"logs/json/{variant}_{qps_str}_{ts}"
            os.makedirs(result_dir, exist_ok=True)

            # Run the benchmark against this variant's own checkpoint
            success = run_benchmark(model_path, qps, num_prompts, result_dir, log_file)

            if success:
                print(f"  ✅ Completed successfully")
            else:
                print(f"  ❌ Failed - check {log_file}")

            # Small delay between runs
            time.sleep(5)

    print("\n" + "=" * 60)
    print("🎉 Benchmark comparison completed!")
    print("\nTo plot the results, run:")
    print("  python plot_benchmark_test_results.py")

if __name__ == "__main__":
    main()