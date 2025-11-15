from typing import Any, Dict, List, Optional

def _load_env(path: str = '.env') -> Dict[str, str]:
    """Lightweight .env loader used internally to avoid forward references.

    Returns dict of KEY -> VALUE.
    """
    data: Dict[str, str] = {}
    try:
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=' in line:
                    key, val = line.split('=', 1)
                    data[key.strip()] = val.strip()
    except FileNotFoundError:
        return {}
    return data

