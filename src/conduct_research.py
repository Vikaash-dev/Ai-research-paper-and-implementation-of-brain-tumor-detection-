import json
import time
from tavily_research import search_tavily, read_api_key

TOPICS = [
    "Dynamic Snake Convolutions deep learning tumor detection",
    "Adan Optimizer vs Adam vs Lion for medical imaging",
    "Physics-informed data augmentation MRI Rician noise elastic deformation",
    "Med-Hammer Rowhammer attacks on Vision Transformers",
    "MobileViT-v2 architecture details",
    "pHash data deduplication for medical datasets"
]

OUTPUT_FILE = "tavily_research_results.json"

def main():
    api_key = read_api_key()
    if not api_key:
        return

    all_results = {}

    for topic in TOPICS:
        print(f"Researching: {topic}")
        # Use basic depth for speed if needed, but advanced is better for "research agent"
        results = search_tavily(topic, api_key, search_depth="advanced", max_results=5)

        if results:
            all_results[topic] = results
            # Polite delay to avoid rate limits if any, though likely not an issue
            time.sleep(1)
        else:
            all_results[topic] = {"error": "Failed to fetch"}

    with open(OUTPUT_FILE, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"Research complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
