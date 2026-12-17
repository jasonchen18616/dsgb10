"""Common options for standalone Responses probes. Parse before making any requests."""
import argparse
import os


def options():
    parser = argparse.ArgumentParser()
    root = os.environ.get('API_URL', 'http://127.0.0.1:9527').rstrip('/')
    parser.add_argument('--base-url', default=root if root.endswith('/v1') else root + '/v1')
    parser.add_argument('--model', default=os.environ.get('MODEL', 'yuelan_qwen_opus_asr_gx_20260421'))
    args = parser.parse_args()
    if not __debug__:
        parser.error('cannot validate with assertions disabled')
    return args.base_url.rstrip('/') + '/responses', args.model
