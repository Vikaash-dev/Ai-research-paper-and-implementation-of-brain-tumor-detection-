"""
Ablation Study for Phoenix Protocol
Comparison of NeuroSnake variants to quantify the impact of specific components.

Variants:
1. Full NeuroSnake (Snake Conv + Separable Self-Attention)
2. No Snake Conv (Standard Conv + Separable Self-Attention)
3. No Separable Attention (Snake Conv + MultiHeadAttention)
4. Baseline (Standard Conv + MultiHeadAttention)
5. CNN Baseline (Original Paper)

Metrics:
- Parameters
- Build Time
- Inference Latency (Batch Size 1, CPU)
- Theoretical FLOPs Proxy (Params)
"""

import tensorflow as tf
import time
import numpy as np
import pandas as pd
from models.neurosnake_model import create_neurosnake_model, create_baseline_model, create_neurosnake_with_coordinate_attention

def measure_performance(model_fn, name, **kwargs):
    """
    Measure performance metrics for a model configuration.
    """
    print(f"\n--- Testing: {name} ---")

    # 1. Build Time & Params
    start_time = time.time()
    try:
        model = model_fn(**kwargs)
    except Exception as e:
        print(f"Failed to build {name}: {e}")
        return None

    build_time = time.time() - start_time
    params = model.count_params()

    # 2. Latency (Warmup + Test)
    input_data = tf.random.normal((1, 224, 224, 3))

    # Warmup
    try:
        _ = model(input_data, training=False)
    except Exception as e:
         print(f"Failed inference {name}: {e}")
         return None

    iterations = 20
    start_time = time.time()
    for _ in range(iterations):
        _ = model(input_data, training=False)
    end_time = time.time()

    latency_ms = (end_time - start_time) / iterations * 1000

    print(f"Params: {params:,}")
    print(f"Build Time: {build_time:.4f}s")
    print(f"Latency: {latency_ms:.2f}ms")

    return {
        "Model": name,
        "Parameters": params,
        "Build Time (s)": round(build_time, 4),
        "Latency (ms)": round(latency_ms, 2)
    }

def run_ablation_study():
    print("="*80)
    print("PHOENIX PROTOCOL ABLATION STUDY")
    print("="*80)

    results = []

    # 1. Full NeuroSnake (Optimization Target)
    results.append(measure_performance(
        create_neurosnake_model,
        "NeuroSnake (Full)",
        use_snake_conv=True,
        use_separable_attention=True
    ))

    # 2. No Snake Conv (Quantify Geometric Adaptability Cost)
    results.append(measure_performance(
        create_neurosnake_model,
        "NeuroSnake (No Snake)",
        use_snake_conv=False,
        use_separable_attention=True
    ))

    # 3. No Separable Attn (Quantify Attention Complexity Cost)
    results.append(measure_performance(
        create_neurosnake_model,
        "NeuroSnake (MHA)",
        use_snake_conv=True,
        use_separable_attention=False
    ))

    # 4. Naive (No Optimizations)
    results.append(measure_performance(
        create_neurosnake_model,
        "NeuroSnake (Naive)",
        use_snake_conv=False,
        use_separable_attention=False
    ))

    # 5. NeuroSnake + Coordinate Attention (Alternative Optimization)
    results.append(measure_performance(
        create_neurosnake_with_coordinate_attention,
        "NeuroSnake (CoordAttn)",
        use_mobilevit=False  # Isolate CA impact
    ))

    # 6. Baseline CNN (Original Paper)
    results.append(measure_performance(
        create_baseline_model,
        "Baseline CNN"
    ))

    # Create DataFrame
    df = pd.DataFrame([r for r in results if r is not None])

    print("\n" + "="*80)
    print("FINAL RESULTS TABLE")
    print("="*80)
    print(df.to_markdown(index=False))

    # Analysis
    print("\n" + "="*80)
    print("INTERPRETATION")
    print("="*80)

    base_latency = df[df['Model'] == 'Baseline CNN']['Latency (ms)'].values[0]
    full_latency = df[df['Model'] == 'NeuroSnake (Full)']['Latency (ms)'].values[0]

    print(f"Baseline Latency: {base_latency} ms")
    print(f"NeuroSnake Latency: {full_latency} ms")

    if full_latency < base_latency * 2:
         print("✅ NeuroSnake is within acceptable complexity range (less than 2x baseline).")
    else:
         print("⚠️ NeuroSnake is significantly heavier than baseline.")

    # Check Separable vs MHA impact
    mha_latency = df[df['Model'] == 'NeuroSnake (MHA)']['Latency (ms)'].values[0]
    sep_diff = mha_latency - full_latency
    print(f"Separable Attention Saving: {sep_diff:.2f} ms per inference")

if __name__ == "__main__":
    run_ablation_study()
