#!/usr/bin/env python3
"""
Deepnote Notebook Launcher
==========================

Triggers the execution of a Deepnote notebook via the API.
See: https://deepnote.com/docs/deepnote-api

Usage:
    python tools/deepnote_launcher.py --project-id <UUID> --notebook-id <UUID> [--api-key <KEY>]
"""

import argparse
import os
import sys
import requests

def launch_notebook(project_id, notebook_id, api_key):
    """
    Trigger notebook execution.
    """
    url = f"https://api.deepnote.com/v1/projects/{project_id}/notebooks/{notebook_id}/execute"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    print(f"🚀 Triggering execution for Notebook {notebook_id} in Project {project_id}...")

    try:
        response = requests.post(url, headers=headers)

        if response.status_code == 202:
            print("✅ Success: Notebook execution triggered (Accepted).")
            print("   The notebook is now scheduled to run on the configured hardware.")
            print("   NOTE: Ensure the notebook is configured to use 'CPU (Compute heavy 2x)' in Deepnote UI.")
            return True
        elif response.status_code == 401:
            print("❌ Error: Unauthorized. Check your API key.")
            print(f"   Response: {response.text}")
            return False
        else:
            print(f"❌ Error: Failed with status code {response.status_code}")
            print(f"   Response: {response.text}")
            return False

    except Exception as e:
        print(f"❌ Error: Exception occurred: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Deepnote Notebook Launcher")

    parser.add_argument('--project-id', type=str, required=True, help='Deepnote Project ID')
    parser.add_argument('--notebook-id', type=str, required=True, help='Deepnote Notebook ID')
    parser.add_argument('--api-key', type=str, default=os.environ.get('DEEPNOTE_API_KEY'),
                        help='Deepnote API Key (default: DEEPNOTE_API_KEY env var)')

    args = parser.parse_args()

    if not args.api_key:
        print("❌ Error: API Key is required. Set DEEPNOTE_API_KEY env var or pass --api-key.")
        sys.exit(1)

    success = launch_notebook(args.project_id, args.notebook_id, args.api_key)
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()
