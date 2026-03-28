import os
import argparse
import json
import requests
import time

def read_api_key(key_file='tavily_key.txt'):
    try:
        with open(key_file, 'r') as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"Error: {key_file} not found.")
        return None

def search_tavily(query, api_key, search_depth="advanced", max_results=5):
    url = "https://api.tavily.com/search"
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": search_depth,
        "include_answer": True,
        "include_raw_content": False,
        "max_results": max_results
    }
    headers = {
        "Content-Type": "application/json"
    }

    try:
        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error querying Tavily API: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Tavily Research Agent")
    parser.add_argument("query", help="The search query")
    parser.add_argument("--depth", default="advanced", choices=["basic", "advanced"], help="Search depth")
    parser.add_argument("--max", type=int, default=5, help="Max results")
    parser.add_argument("--key-file", default="tavily_key.txt", help="Path to API key file")

    args = parser.parse_args()

    api_key = read_api_key(args.key_file)
    if not api_key:
        return

    print(f"Searching Tavily for: '{args.query}'...")
    results = search_tavily(args.query, api_key, args.depth, args.max)

    if results:
        print(json.dumps(results, indent=2))
    else:
        print("No results found or error occurred.")

if __name__ == "__main__":
    main()
