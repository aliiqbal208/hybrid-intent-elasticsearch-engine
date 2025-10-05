#!/usr/bin/env python3
"""
Utility to load environment variables from .env file
"""

import os

def load_env_file(env_file='.env'):
    """
    Load environment variables from .env file
    
    Args:
        env_file (str): Path to .env file
        
    Returns:
        dict: Dictionary of environment variables
    """
    env_vars = {}
    
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if line and not line.startswith('#'):
                    if '=' in line:
                        key, value = line.split('=', 1)
                        # Remove quotes if present
                        value = value.strip('"\'')
                        env_vars[key.strip()] = value
                        # Set in os.environ
                        os.environ[key.strip()] = value
    
    return env_vars

if __name__ == "__main__":
    # Load and print environment variables
    env_vars = load_env_file()
    print("Loaded environment variables:")
    for key, value in env_vars.items():
        # Mask sensitive values
        if 'key' in key.lower() or 'secret' in key.lower():
            value = value[:8] + "..." if len(value) > 8 else "***"
        print(f"  {key}={value}")
