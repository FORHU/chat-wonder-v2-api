"""GET /api/proxy-image only fetches public images (image_proxy.py, server_extras.py).

No outside network: refused addresses fail before any connection, and the rest talk to a local
test server that the fake resolver below names public.test.
"""
import http.server
import socket
import threading
import unittest
from unittest.mock import patch

import image_proxy as ip

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, ctype=None, body=b"", headers=None, length=None):
        self.send_response(status)
        if ctype:
            self.send_header("Content-Type", ctype)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body) if length is None else length))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        routes = {
            "/ok.png": lambda: self._send(200, "image/png; charset=binary", PNG),
            "/pic.svg": lambda: self._send(200, "image/svg+xml", b"<svg onload='alert(1)'/>"),
            "/page": lambda: self._send(200, "text/html", b"<html></html>"),
            "/none": lambda: self._send(200, None, PNG),
            "/missing": lambda: self._send(404, "text/plain", b"nope"),
            "/huge": lambda: self._send(200, "image/png", PNG, length=ip.MAX_BYTES + 1),
            "/to-ok": lambda: self._send(302, headers={"Location": "/ok.png"}),
            "/to-metadata": lambda: self._send(
                302, headers={"Location": "http://metadata.test/latest/meta-data/"}),
            "/to-loopback": lambda: self._send(302, headers={"Location": "http://127.0.0.2/admin"}),
            "/to-port": lambda: self._send(302, headers={"Location": "http://public.test:8080/x.png"}),
            "/to-file": lambda: self._send(302, headers={"Location": "file:///etc/passwd"}),
            "/loop": lambda: self._send(302, headers={"Location": "/loop"}),
            "/nowhere": lambda: self._send(302),
        }
        routes.get(self.path, lambda: self._send(404))()


class _Server:
    def __enter__(self):
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        real_getaddrinfo = socket.getaddrinfo
        real_allowed = ip.ip_allowed

        def fake_getaddrinfo(host, port, *args, **kwargs):
            if host == "public.test":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", self.port))]
            if host == "metadata.test":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", port))]
            if host == "mixed.test":
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port)),
                        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", port))]
            return real_getaddrinfo(host, port, *args, **kwargs)

        def fake_allowed(addr):
            # Only the local test server stands in for a public host.
            return addr == "127.0.0.1" or real_allowed(addr)

        self.patches = [patch.object(ip.socket, "getaddrinfo", fake_getaddrinfo),
                        patch.object(ip, "ip_allowed", fake_allowed)]
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()
        self.httpd.shutdown()
        self.httpd.server_close()


class IpAllowedTest(unittest.TestCase):
    def test_public_addresses_pass(self):
        for addr in ("93.184.216.34", "8.8.8.8", "2606:4700:4700::1111"):
            self.assertTrue(ip.ip_allowed(addr), addr)

    def test_internal_addresses_are_refused(self):
        for addr in ("127.0.0.1", "127.8.9.10", "0.0.0.0", "10.1.2.3", "172.16.0.1", "192.168.1.1",
                     "169.254.169.254", "100.64.0.1", "224.0.0.1", "255.255.255.255", "198.18.0.1",
                     "::1", "::", "fe80::1", "fd00:ec2::254", "fc00::1", "::ffff:127.0.0.1",
                     "::ffff:169.254.169.254", "2002:7f00:1::", "64:ff9b::a00:1", "2001:db8::1",
                     "not-an-ip"):
            self.assertFalse(ip.ip_allowed(addr), addr)


class CheckUrlTest(unittest.TestCase):
    def test_plain_urls_pass(self):
        self.assertEqual(ip.check_url("https://cdn.example.com/a/b.png?w=200"),
                         ("https", "cdn.example.com", 443, "/a/b.png?w=200"))
        self.assertEqual(ip.check_url("http://example.com"), ("http", "example.com", 80, "/"))
        self.assertEqual(ip.check_url("https://example.com:443/x.jpg")[2], 443)

    def test_bad_urls_are_refused(self):
        for url in ("", "   ", "file:///etc/passwd", "ftp://example.com/a.png", "gopher://x/",
                    "//example.com/a.png", "https://user:pw@example.com/a.png",
                    "https://user@example.com/a.png", "http://example.com:8080/a.png",
                    "http://example.com:22/", "https://example.com:99999/", "http:///a.png"):
            with self.assertRaises(ip.ImageProxyError, msg=url):
                ip.check_url(url)


class FetchRefusesInternalHostsTest(unittest.TestCase):
    """These fail at the address check, before any connection is made."""

    def test_internal_hosts(self):
        for url in ("http://127.0.0.1/", "http://localhost/", "http://169.254.169.254/latest/meta-data/",
                    "http://[::1]/", "http://[::ffff:127.0.0.1]/", "http://10.0.0.1/a.png",
                    "http://2130706433/", "http://0x7f000001/", "http://0/", "https://192.168.0.1/"):
            with self.assertRaises(ip.ImageProxyError, msg=url) as ctx:
                ip.fetch_image(url)
            self.assertEqual(ctx.exception.status, 400, url)

    def test_host_with_any_private_address_is_refused(self):
        with _Server():
            with self.assertRaises(ip.ImageProxyError) as ctx:
                ip.fetch_image("http://mixed.test/a.png")
        self.assertEqual(ctx.exception.status, 400)


class FetchTest(unittest.TestCase):
    def test_public_image_is_returned(self):
        with _Server():
            data, ctype = ip.fetch_image("http://public.test/ok.png")
        self.assertEqual(data, PNG)
        self.assertEqual(ctype, "image/png")

    def test_redirect_to_public_image_is_followed(self):
        with _Server():
            data, _ = ip.fetch_image("http://public.test/to-ok")
        self.assertEqual(data, PNG)

    def test_redirects_to_internal_or_odd_places_are_refused(self):
        with _Server():
            for path in ("/to-metadata", "/to-loopback", "/to-port", "/to-file"):
                with self.assertRaises(ip.ImageProxyError, msg=path) as ctx:
                    ip.fetch_image(f"http://public.test{path}")
                self.assertEqual(ctx.exception.status, 400, path)

    def test_redirect_loop_and_empty_redirect(self):
        with _Server():
            for path in ("/loop", "/nowhere"):
                with self.assertRaises(ip.ImageProxyError, msg=path) as ctx:
                    ip.fetch_image(f"http://public.test{path}")
                self.assertEqual(ctx.exception.status, 502, path)

    def test_only_images_are_returned(self):
        with _Server():
            for path in ("/pic.svg", "/page", "/none"):
                with self.assertRaises(ip.ImageProxyError, msg=path) as ctx:
                    ip.fetch_image(f"http://public.test{path}")
                self.assertEqual(ctx.exception.status, 415, path)

    def test_upstream_error_is_502(self):
        with _Server():
            with self.assertRaises(ip.ImageProxyError) as ctx:
                ip.fetch_image("http://public.test/missing")
        self.assertEqual(ctx.exception.status, 502)

    def test_size_cap(self):
        with _Server():
            with self.assertRaises(ip.ImageProxyError) as ctx:
                ip.fetch_image("http://public.test/huge")
            self.assertEqual(ctx.exception.status, 413)
            with self.assertRaises(ip.ImageProxyError) as ctx:
                ip.fetch_image("http://public.test/ok.png", max_bytes=10)
            self.assertEqual(ctx.exception.status, 413)

    def test_environment_proxy_is_not_used(self):
        with _Server(), patch.dict("os.environ", {"HTTP_PROXY": "http://10.0.0.9:3128",
                                                  "http_proxy": "http://10.0.0.9:3128"}):
            data, _ = ip.fetch_image("http://public.test/ok.png")
        self.assertEqual(data, PNG)


class RouteTest(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
            import server_extras
        except ImportError as e:  # the app's requirements aren't installed here
            self.skipTest(f"needs the app's requirements: {e}")
        app = FastAPI()
        app.include_router(server_extras.router)
        self.client = TestClient(app)

    def test_metadata_address_is_refused(self):
        r = self.client.get("/api/proxy-image", params={"url": "http://169.254.169.254/latest/meta-data/"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("private or internal", r.json()["detail"])

    def test_image_comes_back_with_safe_headers(self):
        with patch.object(ip, "fetch_image", return_value=(PNG, "image/png")):
            r = self.client.get("/api/proxy-image", params={"url": "https://cdn.example.com/a.png"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, PNG)
        self.assertEqual(r.headers["content-type"], "image/png")
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")


if __name__ == "__main__":
    unittest.main()
