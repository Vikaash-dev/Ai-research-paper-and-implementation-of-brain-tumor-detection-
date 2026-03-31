## 2026-01-21 - Parallelizing Data Loading
**Learning:** `ProcessPoolExecutor` provided a 3x speedup over sequential loading for image data, while `ThreadPoolExecutor` provided almost no benefit due to the GIL and CPU-bound nature of `Image.resize` and `np.array` conversion.
**Action:** Use `ProcessPoolExecutor` for CPU-intensive data loading tasks in Python, especially when individual tasks are independent and serialization overhead is acceptable.
