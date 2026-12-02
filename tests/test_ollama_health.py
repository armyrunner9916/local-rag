import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

import rag_search as R


class OllamaHealthTests(unittest.TestCase):
    def test_local_health_does_not_initialize_tls_or_proxy(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                self.send_response(200 if self.path == '/api/version' else 404)
                self.end_headers()
                self.wfile.write(b'{}')
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(R, '_ollama', return_value={'url': f'http://127.0.0.1:{server.server_port}'}), \
                 patch('ssl.create_default_context', side_effect=RuntimeError('broken certificate store')):
                self.assertTrue(R.ollama_up())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_remote_https_retains_httpx_tls_handling(self):
        response = Mock(status_code=200)
        with patch.object(R, '_ollama', return_value={'url': 'https://example.org'}), \
             patch.object(R.httpx, 'get', return_value=response) as get:
            self.assertTrue(R.ollama_up())
        get.assert_called_once_with('https://example.org/api/version', timeout=1.5)


if __name__ == '__main__':
    unittest.main()
