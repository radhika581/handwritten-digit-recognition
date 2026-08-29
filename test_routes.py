#!/usr/bin/env python
"""Test script to check registered Flask routes."""
import sys
sys.path.insert(0, '.')

try:
    import app as app_module
    flask_app = app_module.app
    
    print("Flask App Routes:")
    print("-" * 50)
    for rule in flask_app.url_map.iter_rules():
        print(f"{rule.rule} -> {rule.endpoint} {rule.methods}")
    
    print("\n" + "=" * 50)
    print("Testing /api endpoint:")
    with flask_app.test_client() as client:
        response = client.get('/api')
        print(f"Status: {response.status_code}")
        print(f"Data: {response.data}")
        
    print("\nTesting /health endpoint:")
    response = client.get('/health')
    print(f"Status: {response.status_code}")
    print(f"Data: {response.data[:100]}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
